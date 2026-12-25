"""What the switchback modules pass to each other, and the refusal helper with its codes.

panel.py reduces the inputs to a Panel. estimate.py turns one control-treatment pair of it and a
Procedure into a Fit; row.py turns a Fit into a Row. Section numbers are those of
pilot/switchback-method.md.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from fractions import Fraction
from typing import NoReturn

from incr.errors import IncrError, InvalidArgument, InvalidData, OutOfRange, Unsupported

# One exact value per unit, cycle and period: grid[unit][cycle][period], units in roster order.
Grid = Sequence[Sequence[Sequence[Fraction | None]]]


@dataclass(frozen=True, slots=True)
class Law:
    """The assignment law and its arms as declared (§1.5, §2); also all a schedule draw needs."""

    scheme: str  # independent_bernoulli_order, shared_schedule, fixed_count or bernoulli_window
    shared: bool  # True: one draw per block for the whole roster; False: a draw per unit
    periods: int  # periods per cycle: 2 for the paired orders, 1 for a coin per window
    control: str  # the control label
    treatments: tuple[str, ...]  # treatment labels in name order; several only on a per-arm law
    probability_ct: float | None = None  # paired orders: the chance a cycle is control-first
    treated_periods: Mapping[str, int] | None = None  # fixed count: treated periods of each arm
    probability_treated: Mapping[str, float] | None = None  # coin per window: chance of each arm


@dataclass(frozen=True, slots=True)
class Measure:
    """One declared metric as exact period values (§1.2, §3, §7).

    A cell is the exact rational of the inputs (a float counts as its binary value); None marks
    a period with an unmeasured retained step, or a missing forecast. Zero-filled absent events
    of a complete feed are already zeros.
    """

    name: str
    kind: str  # "mean", "conversion" or "ratio": the declared type, never changed by a forecast
    direction: str | None  # the declared preferred direction, "increase" or "decrease", else None
    outcome: Grid  # retained total; for a conversion 1 if any retained value is non-zero, else 0
    denominator: Grid | None = None  # ratio only: retained total of the denominator column
    forecast: Grid | None = None  # forecast-adjusted mean only: the forecast of each period
    forecast_column: str | None = None  # the forecast's column name, for messages
    # Arms with an unmeasured retained step: arm -> (steps unmeasured, first (unit, cycle, period,
    # step) in key order). Empty on the dense route, where a missing value refuses.
    unobserved: Mapping[str, tuple[int, tuple]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Panel:
    """The reduced panel: everything the rows, the diagnostic and admission read (§12).

    panel.py has already refused the data conditions of §6: every label is the control or a
    declared treatment, a paired cycle holds one period of each, and a fixed-count cycle holds
    the declared count of every arm. Admission (§2.2) is not done here: schedule.py judges it.
    """

    law: Law
    units: tuple[str, ...]  # the roster in text order: declared with a log, else observed
    cycles: int  # cycles per unit, numbered from 0
    labels: Sequence[Sequence[Sequence[str]]]  # the arm of every unit, cycle and period
    measures: tuple[Measure, ...]  # the metrics in declared order
    washout_steps: int
    observation_steps: int
    carryover_order: int
    burnout_steps: int
    events_outside: tuple[int, int] | None = None  # calendar only: events before start, after end
    assignment: object = None  # the declaration; only compared for equality with an envelope's


@dataclass(frozen=True, slots=True)
class Procedure:
    """What one metric's rows take from the plan (§4.3, §4.4, §4.6)."""

    role: str  # "primary", "guardrail" or "unassigned"
    alpha: float  # the level of each row, after the split over primaries and arms
    alternative: str  # "two-sided", "greater" or "less"
    null_abs: float  # the additive null: 0, or a guardrail's signed margin
    variance_bound: float | None = None  # the bound of a declared variance envelope, else None
    cycles_per_unit: int | None = None  # the cycles per unit that envelope was declared for


@dataclass(frozen=True, slots=True)
class Fit:
    """One estimator's answer for one metric and arm pair, before the row is made (§2, §3)."""

    point: float | None = None  # the additive estimate; None when there is no point
    centre: Fraction | None = None  # the exact estimate for the test and outward bounds;
    # None on the paired laws, whose interval and tail use the rounded point
    se: float | None = None  # standard error; 0.0 with reason "zero_standard_error"
    dof: float | None = None
    reason: str | None = None  # why there is no point or no test (§5), else None
    arm: str | None = None  # "treatment" or "control": the arm a denominator reason names
    # For the lift (§4.5): control level, its dof, var_a, var_c and cov; None if not recorded.
    control: tuple[float, float | None, Fraction, Fraction, Fraction] | None = None
    mean_slope: float | None = None
    # Variance envelope only (§4.6): it sets its own bounds and tail.
    lb: float | None = None
    ub: float | None = None
    p_value: float | None = None
    side: str | None = None  # "greater", "less" or "split": the sign of the tested residual
    effective_alpha: float | None = None
    refusal_probability_upper: float | None = None
    residual_cutoff: float | None = None


@dataclass(frozen=True, slots=True)
class Row:
    """One result row in full detail, under today's column names (§11).

    Values are final: row.py has applied today's rule that a result shows p_value only when
    some row is fixed-count, per-window, ratio or forecast-adjusted, and stat_sig only on
    fixed-count and per-window laws. Null is None.
    """

    metric: str
    metric_type: str
    treatment_group: str
    control_group: str
    comparison: str  # "<treatment> vs <control>"
    alternative: str
    role: str
    method: str
    reference: str
    estimand: str
    randomization_law: str
    independence_grain: str
    alpha: float
    null_abs: float
    n_units: int
    n_cycles: int
    retained_steps: int
    washout_steps: int
    observation_steps: int
    carryover_order: int
    point_available: bool
    value_scale: str = "absolute"
    open_side: str | None = None
    residual_side: str | None = None
    estimate: float | None = None
    standard_error: float | None = None
    dof: float | None = None
    lb: float | None = None
    ub: float | None = None
    p_value: float | None = None
    stat_sig: bool | None = None
    lift: float | None = None
    lift_lb: float | None = None
    lift_ub: float | None = None
    mean_control: float | None = None
    mean_slope: float | None = None
    effective_alpha: float | None = None
    residual_p_value: float | None = None
    residual_cutoff: float | None = None
    refusal_probability_upper: float | None = None
    probability_ct: float | None = None
    treatment_probability: float | None = None
    n_blocks: int | None = None
    ct_cycles: int | None = None
    tc_cycles: int | None = None
    minimum_cycles_per_unit: int | None = None
    maximum_cycles_per_unit: int | None = None
    periods_per_cycle: int | None = None
    treated_periods: int | None = None
    control_windows: int | None = None
    treated_windows: int | None = None
    assigned_control_windows: int | None = None
    assigned_treated_windows: int | None = None
    excluded_units: int | None = None
    relative_unavailable_reason: str | None = None  # why the lift or its bounds are missing
    reason: str | None = None  # why the estimate or its test is missing, with the arm if any


FULL = tuple(column.name for column in fields(Row))
DEFAULT = ("metric", "treatment_group", "estimate", "lb", "ub", "p_value")
DEFAULT += ("lift", "lift_lb", "lift_ub", "n_units", "method", "reason")

# Every refusal of switchback analysis and drawing: code -> (class, what it covers).
CODES: dict[str, tuple[type[IncrError], str]] = {
    "invalid_option": (InvalidArgument, "an option is not one of its allowed values"),
    "out_of_range": (OutOfRange, "alpha is not in (0, 1), or a one-sided level is 0.5 or more"),
    "frame": (InvalidArgument, "the data, log or forecasts are not an eager dataframe"),
    "assignment": (InvalidArgument, "the law, periods, window or calendar do not fit together"),
    "identification": (InvalidArgument, "the control, treatments or allocation do not fit the law"),
    "columns": (InvalidArgument, "a role or metric column is absent, reused or not allowed here"),
    "observation_schedule": (
        InvalidArgument,
        "the roster, cycles, draw seed or draw columns are invalid, or differ from the drawn log",
    ),
    "metrics": (InvalidArgument, "the metric list is empty, repeats a name or names no kind"),
    "plan": (InvalidArgument, "the plan names an unknown metric or a guardrail without a side"),
    "reference": (InvalidArgument, "a contrast reference does not fit the law, metric or design"),
    "labels": (InvalidData, "a unit or arm label is null, empty or not text"),
    "domain": (InvalidData, "cycles, periods or steps are not the expected whole numbers"),
    "schedule": (InvalidData, "rows are duplicated, missing or give a cycle the wrong arms"),
    "assignment_unrecorded": (InvalidData, "the log lacks an arm for a declared period"),
    "observation": (InvalidData, "a response is off the log, repeats a step or names another arm"),
    "event_times": (InvalidData, "event times are not timestamps, are null or miss the horizon"),
    "missing_value": (InvalidData, "an outcome is null where every step must be measured"),
    "value": (InvalidData, "an outcome is not numeric, not finite or not 0/1 for a conversion"),
    "overflow": (OutOfRange, "a total, contrast or bound cannot be held as a finite number"),
    "units": (InvalidData, "fewer than two independent units where the interval needs them"),
    "implausible_split": (InvalidData, "the realized orders contradict the declared probability"),
    "support": (InvalidData, "the schedule cannot support a comparison, or no draw could"),
    "draw_space": (OutOfRange, "a cycle has more possible orders than one draw can address"),
    "metric": (Unsupported, "a metric kind or option switchbacks do not analyse"),
    "forecast": (Unsupported, "the forecast table is absent, unused, incomplete or not earlier"),
    "event_coverage": (Unsupported, "zero-for-absent and the complete-feed list disagree"),
    "plan_unsupported": (Unsupported, "secondaries or relative margins on a switchback"),
    "reference_unsupported": (Unsupported, "a contrast reference under a per-window law"),
}


class ReliabilityWarning(UserWarning):
    """A result whose interval may be unreliable (§11.1): `code` names the case.

    `context` holds the case's facts under today's names: `minority_arm`, `retained_windows`
    and `threshold` for "few_minority_windows"; `excluded_units` and `units` for
    "excluded_units".
    """

    def __init__(self, code: str, message: str, context: Mapping[str, object]) -> None:
        super().__init__(code, message, context)
        self.code, self.message, self.context = code, message, dict(context)

    def __str__(self) -> str:
        return self.message


def _plain(value: object) -> object:
    """The value as plain picklable data; anything else as its repr."""
    if value is None or isinstance(value, bool | int | float | str | Fraction):
        return value
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, Sequence | set | frozenset):
        return tuple(_plain(item) for item in value)
    return repr(value)


def refuse(
    code: str, *, field: str, value: object, reason: str, route: str, allowed: object = None
) -> NoReturn:
    """Raise the code's error class: the field and value at fault, why, and the way forward."""
    kind, _ = CODES[code]
    raise kind(
        code, field=field, value=_plain(value), allowed=_plain(allowed), reason=reason, route=route
    )
