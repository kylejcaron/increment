"""The types the core and the units pass to each other, from the data read to the finished row.

Reading holds what the data says, a Cell is one estimate that can be tested again, a Test is
what the plan asks of it and a Row is the answer. Arm and segment labels are text throughout.
"""

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date as Date
from datetime import datetime
from itertools import product
from typing import TYPE_CHECKING, NamedTuple

from increment import _units
from increment.design import label
from increment.metrics import Metric

if TYPE_CHECKING:  # only named here, so that a saved result opens without NumPy
    import numpy as np

    from increment.moments import Moments

# What a table's column holds, by name: "number", "boolean", "category" or "time".
Schema = Mapping[str, str]

# A day: a date, or the label of a day column of numbers or of text such as "d9".
Day = Date | str | int | float
NUMBERED = re.compile(r"([^+\-0-9]*)([+-]?\d+)")  # a day as a label: d1, d-1, day_10

# Columns of moments that no table has, by name.
SIZE = "(units)"  # the size of each cluster, in the moments of whole clusters
UPTAKE = "(uptake)"
# 1.0 for a unit that took up an encouragement, else 0.0; of a cluster, how many
TAKEN = "(outcome of takers)"  # the metric's outcome where the unit took it up, else 0.0

# Why a number of a row is missing: the words of `Row.reason`, beside a custom statistic's own.
REASONS = {
    "nonpositive_mean": "there is no estimate of the lift, because an arm's mean is zero or below "
    "or nobody in control converted",
    "zero_variance": "an arm's values are all the same, so the lift has no error",
    "unreliable_lift": "an arm's value is too close to zero for its noise",
    "zero_relative_variance": "the lift has no error",
    "no_values": "an arm enrolled units and none has a value of this metric",
    "no_units": "no unit of the arm is here",
    "not_a_count": "a value is not a whole number: within one merged list only counts and yes or no "
    "are compared",
    "too_few_units": "an arm has too few units or clusters with a value, or a part of it has",
    "unknown_spread": "an arm's standard deviation is not given, so there is no error",
    "weak_denominator": "a ratio's denominator is too close to zero for its noise",
    "zero_denominator": "an arm's mean denominator is zero",
    "nonpositive_denominator": "the mean denominator of an arm, or with a covariate of a cluster, "
    "is below zero",
    "too_few_for_quantile": "too few units to bound this quantile at this level",
    "nonpositive_quantile": "the quantile or the lower end of its bounds is zero or below",
    "beyond_exact_test": "the exact test cannot resolve a level this strict with this many units",
    "not_representable": "a number of the row is too large or too small to hold",
    "disconnected_interval": "the lifts not ruled out lie in two pieces or have no end",
    "one_sided": "the test looks one way, and the interval has only the end that it needs",
    "not_selected": "of rows selected together at a false discovery rate, this one was left out",
    "missing_covariate": "a unit has no value of the covariate, and covariate_missing= gives no rule",
    "constant_covariate": "the covariate is the same for every unit of each arm, or has the same "
    "mean in every cluster",
    "redundant_covariates": "one covariate follows from the others",
    "rare_category": "a level of a category has fewer than two units in an arm: merge rare levels",
    "too_many_covariates": "too many covariates or levels for this many units or clusters",
    "interval_only": "over clusters, a margin in the metric's units is judged by the interval alone",
    "unsupported_construction": "the design does not give every number of this row: an empty one has no estimate",
    # A statistic of your own, which is in no family.
    "not_finite": "your statistic gave NaN or infinity",
    "not_stated": "your statistic gives no interval, or no estimate",
    # An encouragement's effect on takers, which is never in a family.
    "weak_first_stage": "the encouragement moved uptake too little to divide by",
    "negative_first_stage": "the encouragement lowered uptake",
    # A switchback's own; it selects among no families, so they are in neither set below.
    "unobserved_response": "a step that counts was not measured, and no rule says what that means",
    "missing_forecast": "a period has no forecast",
    "missing_position_support": "at a position of the cycle this arm or control always or never runs",
    "too_few_windows": "no unit has two windows of this arm and two of control",
    "too_few_repeats": "too few independent units, blocks or windows for an error",
    "too_few_schedules": "this size leaves too few other schedules for a test to reach this level",
    "common_schedule": "the schedule drawn is so likely under its law that the effects not ruled out "
    "have no end",
    "high_leverage": "one unit, cluster, block or window carries too much of the fit for its error "
    "to be trusted",
}
# A cell with one of these, known from the number of units alone, was never a hypothesis: it is in
# no family and is not counted when a level is split. "too_few_units" is so only by segment: in rows
# that are not split it stays, as one that is surely not selected.
NEVER_MEMBER = frozenset({"no_units", "too_few_units"})
# A row without a p-value for one of these stays among the metrics selected together, as one that
# is surely not selected; for any other reason the selection itself is refused.
NEVER_SELECTED = frozenset(
    {"nonpositive_mean", "zero_variance", "unreliable_lift", "zero_relative_variance", "no_values"}
    | {"missing_covariate", "constant_covariate", "redundant_covariates", "rare_category"}
    | {"too_many_covariates", "high_leverage", "too_few_for_quantile", "nonpositive_quantile"}
    | {"not_representable", "too_few_units", "unknown_spread", "not_a_count", "weak_denominator"}
)

EXACT_FLOOR = 1e-9  # the least one-sided p-value of the exact test itself, whatever the counts

# What gave a row its p-value, or its interval when there is none: the words of `Row.method`.
METHODS = {
    "welch": "each arm's own spread, and Student's t",
    "fieller": "the set of lifts that the joint error of two arms does not rule out",
    "exact": "a conversion's counts, whatever their size",
    "regression": "a regression on covariates: several, a category, or any over whole clusters",
    "order_statistic": "bounds on a quantile from the ordered values",
    "custom": "a statistic of your own",
    "index": "a surrogate index's arm means, with the error of its weights added",
    "paired_t": "the differences of each unit's two values, and Student's t",
    "wald": "an encouragement's effect on takers, or its uptake",
    "asymptotic": "a boundary that holds at every look, for many units",
    "iptw": "units weighted by their chance of the arm they chose",
    "aipw": "such weights, and a model of the outcome",
    "dml": "models of the choice and of the outcome, both taken out",
    "switchback_unit_t": "a switchback whose units each drew their order, by Student's t",
    "switchback_block_t": "a switchback whose units share one order, by Student's t",
    "switchback_unit_schedule": "a switchback whose units each drew their order, tested over the "
    "schedules its law could draw",
    "switchback_block_schedule": "a switchback whose units share one order, tested over the "
    "schedules its law could draw",
    "switchback_window_welch_t": "a switchback with a coin per window",
    "switchback_ratio_t": "a ratio over a switchback",
    "switchback_forecast_t": "a switchback adjusted by a forecast",
}

# A long-term row's error from its own users, and the degrees of freedom of its index's weights:
# full detail names them, so a table of estimates is answered as the result it came from.
USERS_DIFF_SE, USERS_LOG_LIFT_SE, WEIGHTS_DF = "users_diff_se", "users_log_lift_se", "weights_df"
USERS_DIFF_DF, USERS_LOG_LIFT_DF = "users_diff_df", "users_log_lift_df"

# The cautions a result can come with: the words of `Note.code`, beside those of REASONS, which are
# used where a covariate is left out for one of them.
NOTES = {
    "steps_unordered": "a ratio whose numerator the measures do not say comes after its "
    "denominator",
    "power_off_test": "a plan's power from the formula was measured away from the test's for "
    "this law",
    "unsupported_schedule": "a schedule cannot support the comparison",
    "draws_near_level": "the p-value of this row is within twice its standard error of the level, "
    "so it is borderline",
    "not_checked": "no past experiment has checked the surrogate index behind a row",
    "checked": "past experiments have checked the surrogate index behind a row, with its gap "
    "and its spread",
    "own_model_error_not_counted": "the error of the model that scored a column is not in the "
    "interval",
    "weights_error_left_out": "the test for a difference, the spread and "
    "`incr.heterogeneity.contrast` leave out the error that a long-term metric's rows share; where "
    "segments move different inputs they find differences too often",
    "shared_error_unknown": "how much of their error long-term rows share could not be read from "
    "the table, so where one index read them all, pooled and shrunken effects and a rollout's "
    "chances can be too sure; for the segments of one experiment, give the result or its "
    "full-detail table",
    "few_clusters": "with so few clusters intervals can be too narrow",
    "imprecise_denominator": "a ratio's denominator is imprecise",
    "skewed_denominator": "a ratio's denominator is skewed for this many units",
    "unchecked_denominator": "the skew of a ratio's denominator could not be checked",
    "covariate_imbalance": "a covariate differs between the arms by more than chance explains",
    "covariate_filled": "units without a value of a covariate were given one",
    "covariate_gaps_differ_by_arm": "a covariate is missing more often in one arm than another, and "
    "its gaps were filled with a number",
    "covariate_gap_filled": "too few units lack a covariate for the gap to have an effect of its own",
    "covariate_widens": "adjusting for the covariate made the interval wider",
    "adjusted_small_arm": "adjusting with so few units in an arm makes intervals too narrow",
    "adjusted_small_counts": "counts this small are tested exactly only without a covariate",
    "missing_differs_by_arm": "values are missing more often in one arm than another",
    "values_skipped": "units without a value of a metric are left out of it",
    "single_precision": "values of 32 bits hold seven digits, and the spread may be their rounding",
    "values_limited": "how many values `cap` and `floor` moved",
    "merged_lists": "every user saw both rankers in one list",
    "first_picks": "the competing pairs in which each ranker's item was placed first, which a fair "
    "merge splits in half",
    "segment_without_value": "the segment '__null__' holds the units without a value",
    "segments_differ_by_arm": "arms are unlike between segments, as if treatment changed the segment",
    "skewed_segments": "skewed values: segments without an effect are reported too often",
    "small_segments": "a segment has few units in an arm",
    "small_days": "a day has few units in an arm",
    "many_segments": "so many segments that most have no numbers",
    "few_units_posterior": "a posterior from so few units can be too sure",
    "window_not_over": "many units entered too late for their window to be over",
    "table_starts_late": "units entered before the table's first day, and those days count as 0",
    "conflicting_units": "units were seen in more than one arm, and are left out",
    "no_events": "a measure found no event",
    "events_end_early": "a table stops before the day it is said to be complete for",
    "events_in_future": "events of a day that is not here yet are left out",
    "exposure_day_whole": "dates have no time, so the day of exposure counts whole",
    "exposures_torn": "rows of the exposures have no unit or no time, and are left out",
    "only_triggered": "only the units whose trigger fired are compared",
    "exposed_before_start": "units seen before the first day are left out",
    "events_skipped": "events without a value are left out, and their units stay",
    "late_needs_exclusion": "why an effect on takers is not given",
    "uptake_unwindowed": "uptake is counted without an end",
    "no_uptake_in_control": "nobody in control took it up",
    "near_weak_first_stage": "the encouragement moved uptake little",
    "not_randomized": "units chose their arm",
    "covariate_gaps": "what was done with missing covariates",
    "units_left_out": "units that no estimate uses",
    "site_total_too_small": "the whole site's total is less than what the enrolled units had",
    "unbalanced": "covariates still differ between the arms once weighted",
    "uneven_weights": "unequal weights leave few units' worth of data: intervals can be too narrow",
    "small_training": "models learned from few units for their columns: intervals can be too narrow",
    "unseen_levels": "a level of a category that a model never saw",
    "weighted_effect": "the effect is not the average over all units",
    "chances_taken_as_known": "the error leaves out that the weights were estimated",
    "approximate_t": "tests rest on few independent repeats",
    "direction_not_settled": "the test rules out the effect it tests against, but not every effect "
    "above and below it, so the data do not settle which way the effect goes",
    "few_windows": "an arm has few windows",
    "few_events": "the arm with fewer windows has few with an event, or few without one",
    "small_pilot": "a plan rests on the noise of few units, clusters or cycles",
    "baseline_span": "a plan's numbers come from a week of the past table other than the weeks it "
    "runs, so its power may differ",
    "different_start": "the traffic and the baseline begin on different days, so each week pairs "
    "users of other days",
    "trigger_delay_not_counted": "a plan's days count no time from assignment to a trigger",
    "window_not_counted": "a plan's days count no window of a metric",
    "unobserved_response": "steps that count have no value",
    "skewness_unknown": "a plan of looks at unequal arms takes values to be symmetric",
    "unplanned_segments": "units in segments the plan of looks does not name",
    "skewed_for_looks": "skewed values in unequal arms: a look compares a part of the larger arm",
    "untidy_arms": "an arm's label is empty or has a space at an end, and is an arm of its own",
    "arms_off_plan": "the arms do not have, or once did not have, the planned shares",
    "trigger_off_plan": "the treatment changes for whom the trigger fires",
    "entry_not_dated": "the arm sizes were checked in all, as no day of entry could be read",
    "tied_values": "repeated values make a percentile's interval wider than usual",
    "no_spread": "an arm's units all have one value, and the other arm's spread stands in for theirs",
    "late_not_sequential": "a look gives no effect on takers",
    "equal_segments": "every segment has the same estimate",
    "no_scale": "control's mean is unknown or near zero, so no difference has a typical size",
    "two_levels": "two intervals of a segment hold at different confidence",
}

# A row's conclusion: the words of `Row.finding`.
FINDINGS = ("better", "worse", "higher", "lower", "no_worse", "inconclusive", "unavailable")
FINDINGS += ("monitoring", "reported")  # a day's row, and one that concludes nothing

SCALES = ("lift", "diff", "own")  # of a row's effect; "own": a custom statistic's
VERDICTS = ("pass", "block", "not_evaluated")
# The codes behind a verdict: the words of `Decision.reasons`.
DECISION_REASONS = {
    "incomplete_scope": "no row here is one to decide on: no row compares launching both "
    "experiments with launching neither",
    "split_scope": "no row here is one to decide on: a split by segment or by day shows how the "
    "effect varies, not the decision on the whole",
    "primary_unavailable": "no primary is declared, or a primary's row has no test",
    "primary_inconclusive": "a primary is not shown to differ, or to stay within its margin",
    "primary_worse": "a primary moved the wrong way",
    "direction_not_established": "a primary differs, and which way is not settled",
    "direction_unspecified": "a two-sided primary differs, and does not say which way is better",
    "guardrail_unavailable": "a guardrail's row has no test",
    "guardrail_inconclusive": "a guardrail is not shown to stay within its margin",
    "guardrail_worse": "a guardrail is shown to lose more than its margin allows",
    "allocation_mismatch": "the arm sizes do not fit the planned shares",
    "trigger_mismatch": "all users fit the planned shares, and those the trigger picked do not",
    "allocation_not_declared": "the design does not say which shares were planned",
    "allocation_not_checked": "the arm sizes cannot be checked with this design or source",
}
# The decision line of a result of the whole experiment in which no metric has a role.
NO_ROLE = (
    "not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin "
    "to what must not get worse"
)


class Slice(NamedTuple):
    """Which moments: the key of `Reading.moments`."""

    # The metric's name: the units it uses, after its missing-value policy. None: all enrolled units.
    metric: str | None
    arm: str
    segment: str | None = None  # None: not split by segment
    date: Day | None = None  # the row's day; None: the whole table


class Key(NamedTuple):
    """Which row: one metric and treatment arm, and what the call was split by."""

    metric: str | None  # None on a row about the arm and no metric, such as its uptake
    arm: str  # the treatment arm; control is the reading's
    segment: str | None = None
    date: Day | None = None
    estimand: str | None = None
    # "itt", "uptake" or "late" under an encouragement; "unadjusted" where units chose their arm


@dataclass(frozen=True, slots=True, eq=False)
class Units:
    """One entry per assigned unit, in the order units arrived: by exposure, then id.

    Without an exposure column the order is the table's. Every array has the same length.
    """

    arm: "np.ndarray"  # arm label, text
    id: "np.ndarray | None" = None  # unit ids as given; None when the call names no unit column
    cluster: "np.ndarray | None" = None  # cluster labels as given; None without clusters
    segment: "np.ndarray | None" = None  # segment label, text; None without `by`
    exposed: "np.ndarray | None" = None
    # first exposure: days, timestamps or numbers; None: not named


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
    # why the arm sizes cannot be tested, whatever was planned: "observational"
    # (nothing was assigned), "fixed_by_design" (a schedule fixes them)
    # or "not_counted" (`units` is the largest n of any metric, not an enrolment count); None: they can
    entered: Mapping[tuple[float, str], int] | None = None
    # (day as a number, arm) -> how many of `units` entered on it; empty: the column of when they
    # entered tells no days; None: there is no such column, or clusters were assigned


@dataclass(frozen=True, slots=True)
class Trigger:
    """The units a trigger picked after assignment, and how complete the events behind them are."""

    arms: Arms  # the triggered units, and clusters, by arm; `shares` as planned for all units
    # Metric -> the last day seen and the last known complete; None: the source cannot say.
    days: Mapping[str, tuple[Date, Date | None] | None]
    feeds: Mapping[str, datetime | None]  # source of events -> complete through; None: not known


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

    def __str__(self) -> str:
        """The line it is printed as, with what it is about first."""
        about = filter(None, (self.metric, self.segment, label(self.date), self.arm))
        return ": ".join(filter(None, ("note", " ".join(about), self.message)))


def note_on(key: Key, code: str, message: str, **details: object) -> Note:
    """A caution about one row."""
    return Note(code, message, key.metric, key.arm, key.segment, key.date, details)


@dataclass(frozen=True, slots=True, eq=False)
class Reading:
    """Everything one analysis needs of the data: one per segment column and trend."""

    metrics: tuple[Metric, ...]  # in declared order
    control: str  # the control arm's label
    arms: Arms  # every assigned unit, also where the rows are of the triggered ones alone
    moments: "Mapping[Slice, Moments]"
    # An arm with units there, none of which this metric keeps, has a Moments with n = 0; a missing
    # key means the arm has no units there at all. The first stays in a family, the second does not.
    segments: tuple[str, ...] = ()  # the labels rows are given for, in order; empty without `by`
    dates: tuple[Day, ...] = ()  # the days rows are given for, in order; empty without `trend`
    units: Units | None = None  # None: the source keeps aggregates only
    # With `trend=` a date gives that day's values, NaN for a unit that does not count yet; a
    # metric's days are asked for in the order of `dates`, each once.
    values: "Callable[[Metric, Day | None], Mapping[str, np.ndarray]] | None" = None
    # `values(metric, date)`: the metric's columns and what its unit asked for, by name, aligned
    # with `units`; floats, a category as text. The missing-value rules, `cap` and `floor` are
    # applied: an outcome of NaN is a unit this metric leaves out. A column a unit asked for is as
    # it is: NaN where missing, an infinity kept. None as for `units`
    notes: tuple[Note, ...] = ()
    backend: str | None = None  # "polars", "pandas" or "pyarrow": the library results come back in
    source: str | None = None  # the data's snapshot identifier; None for a dataframe
    # Only the unit that filled it opens it. A table's is an empty dict, in which the design's unit
    # keeps what several metrics share.
    payload: object = None
    trigger: Trigger | None = None  # None: no trigger was declared
    skewness: Mapping[tuple[str, str], float] = field(default_factory=dict)
    # (metric, segment) -> that of its values around their arm's average, where it is beyond noise;
    # only for rows by segment of a table that is read once
    segment_arms: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    # segment -> units by arm, as `arms` counts them; empty without `by`, or where the source keeps
    # no such counts

    def pairs(self, metric: str | None) -> "Iterator[tuple[Key, Moments | None, Moments | None]]":
        """Each row's key with the moments of control and of its arm: by day, segment, then arm."""
        arms = [arm for arm in self.arms.units if arm != self.control]
        for date, segment, arm in product(self.dates or (None,), self.segments or (None,), arms):
            both = (Slice(metric, one, segment, date) for one in (self.control, arm))
            yield Key(metric, arm, segment, date), *map(self.moments.get, both)


@dataclass(frozen=True, slots=True)
class Needs:
    """What a unit asks the reader to collect for one metric, before data is read once."""

    # Columns beyond the metric's own: summed, or with `values` given by `Reading.values` alone.
    columns: tuple[str, ...] = ()
    moments: bool = True  # sums of the metric's columns, then these, in that order
    # With `values` too, the metric's covariates are left out of the sums.
    values: bool = False  # one value per unit; an aggregates-only source must refuse
    clusters: bool = False  # each cluster's row, where whole clusters were assigned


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

    def spent(self, *, clustered: bool = False, tested: bool = False) -> float:
        """The chance beyond both ends of a central interval together: one minus its confidence.

        A one-sided test shows both its bounds, and so spends its level twice. A selected one spends
        the family's level on both together, except where whole clusters were assigned, and where
        the interval is the `tested` one: each of its ends then has the level the p-value is read at.
        """
        once = self.side == "two-sided" or (self.opens and not clustered and not tested)
        return self.level if once else 2.0 * self.level

    def confidence(self, lower: float | None, upper: float | None, spent: float) -> float | None:
        """How often an interval with these ends covers the truth: both spend `spent`, one `tail`."""
        if lower is None and upper is None:
            return None
        return 1.0 - (self.tail if None in (lower, upper) else spent)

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
    confidence: float | None = None
    # share of the time such an interval covers; may differ by scale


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
    control: float | None = None  # the arm's average, ratio or rate; adjusted, where the lift is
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


def tipping_gap(row: Row, test: Test) -> float | None:
    """How much the effect may differ before the row's interval reaches zero, or its margin.

    The ratio less one for a lift, the difference for a diff; a null of 0 is the same on both, so
    there the row's own scale is used. None where the interval holds the null, or shows no such end.
    """
    scale = row.scale if test.null == 0 else test.scale
    effect = row.lift if scale == "lift" else row.diff
    if effect is None or effect.point is None:
        return None
    lower, upper = test.shown(effect.lower, effect.upper)
    end = lower if effect.point > test.null else upper
    if end is None or (end - test.null) * (effect.point - test.null) <= 0.0:
        return None
    if scale == "diff":
        return test.null - end
    return (1.0 + test.null) / (1.0 + end) - 1.0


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
    # why there is no estimate, when that is known before any test: the reason of every cut's row.
    # None: a test must be cut to know. Whether the cell still counts in its family is for
    # NEVER_MEMBER to say: one with "no_values" does


@dataclass(frozen=True, slots=True)
class Verdict:
    """A verdict, the codes behind it, and the metrics each is about."""

    verdict: str  # one of VERDICTS
    reasons: tuple[str, ...] = ()  # words of DECISION_REASONS, in alphabetical order
    metrics: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # by reason

    def __str__(self) -> str:
        """The verdict with its reasons, then what each of these means."""
        return "\n".join((self._line(), *_meant(self.reasons)))

    def _line(self, named: Mapping[str, str] | None = None) -> str:
        """The verdict and, in brackets, each reason with its metrics, written as `named` has them."""
        named, whys = named or {}, []
        for code in self.reasons:
            about = ", ".join(named.get(name, name) for name in self.metrics.get(code, ()))
            whys.append(f"{code}: {about}" if about else code)
        return f"{self.verdict} ({'; '.join(whys)})" if whys else self.verdict


@dataclass(frozen=True, slots=True)
class Decision(Verdict):
    """The experiment's verdict, which every treatment arm has to earn, and that of each arm."""

    arms: Mapping[str, Verdict] = field(default_factory=dict)  # none by segment or by day

    def __str__(self) -> str:
        """As a verdict, with the line of each arm where there are several: its reasons may differ."""
        arms = self.arms if len(self.arms) > 1 else {}
        each = (f"for {arm}: {one._line()}" for arm, one in arms.items())
        codes = (code for one in (self, *arms.values()) for code in one.reasons)
        return "\n".join((self._line(), *each, *_meant(codes)))


def _meant(codes: Iterable[str]) -> list[str]:
    """A line for each reason of a decision, once, saying what it means."""
    found, known = dict.fromkeys(codes), DECISION_REASONS
    if any(code not in known for code in found):  # a unit's own word; only then, as it loads them
        known = _units.vocabularies() | known
    return [f"{code}: {known[code]}" for code in found if code in known]
