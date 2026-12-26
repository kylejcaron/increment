"""The switchback declarations with their checks, the allocation rule and the metric options.

Section numbers are those of pilot/switchback-method.md (§1.5, §6).
"""

import math
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from numbers import Integral, Real
from typing import ClassVar, NoReturn

from incr.metrics import Metric, as_call
from incr.switchback.types import Law, refuse

GRAINS = ("unit_cycle", "shared_block")
KINDS = ("mean", "conversion", "ratio")
DIRECTIONS = (None, "increase", "decrease", "neutral")
MEANINGS = ("retained_total", "pre_normalized_retained_mean")
PROVENANCE = ("assumption_id", "assumption_version", "justification", "declaration_id")
# An ISO 8601 duration in weeks, days, hours, minutes and seconds, such as P1DT12H or PT30M.
SPANS = {"weeks": "W", "days": "D", "hours": "H", "minutes": "M", "seconds": "S"}
SPAN = re.compile(
    "P{}{}(?:T{}{}{})?".format(*(rf"(?:(\d+(?:\.\d+)?){s})?" for s in SPANS.values()))
)


def no(code: str, field: str, value: object, reason: str, route: str) -> NoReturn:
    """Refuse under a code of types.CODES: the field and value at fault, why, the way forward."""
    refuse(code, field=field, value=value, reason=reason, route=route)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def spelled(value: object, kind: type = float) -> object:
    """A number written as text, a Decimal or another numeric type, as the float it spells.

    With kind=int it is the whole number it equals instead. A boolean, a count with a fraction
    or in exponent form, a float count of 2**63 or more, and anything that does not read as a
    number come back as given, for the check that follows to refuse.
    """
    if isinstance(value, bool) or not isinstance(value, str | Decimal | Real):
        return value
    if kind is int and isinstance(value, Integral):
        return int(value)
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return value
    if kind is float:
        return number
    exponent = isinstance(value, str) and "e" in value.lower()
    too_wide = isinstance(value, float) and abs(value) >= 2**63
    return int(number) if number.is_integer() and not exponent and not too_wide else value


def _set(declaration: object, **values: object) -> None:
    """Store checked, converted values on a frozen declaration."""
    for name, value in values.items():
        object.__setattr__(declaration, name, value)


def _whole(name: str, value: object, least: int, code: str = "assignment") -> int:
    """A count: an int of at least `least`. A boolean or any other type is refused."""
    if type(value) is not int or value < least:
        allowed = f"a whole number of at least {least}"
        no(code, name, value, f"{name} must be {allowed}", f"pass {allowed}")
    return value


def _chance(name: str, value: object) -> float:
    """A probability strictly between 0 and 1, converted as `spelled` converts."""
    chance = spelled(value)
    if not isinstance(chance, float) or not 0.0 < chance < 1.0:
        allowed = "a number strictly between 0 and 1"
        no("assignment", name, value, f"{name} must be {allowed}", f"pass {allowed}")
    return chance


def _shares(name: str, shares: object, check: Callable, grain: object) -> object:
    """One checked share, or the checked share of each treatment label; the grain is checked too."""
    if isinstance(shares, Mapping):
        if not shares or not all(map(_text, shares)):
            reason = f"a per-arm {name} maps each treatment label to its share"
            no("assignment", name, shares, reason, "pass one share, or a share for each arm")
        shares = {arm: check(f"{name}[{arm}]", share) for arm, share in shares.items()}
    else:
        shares = check(name, shares)
    if grain not in GRAINS:
        reason = "independence_unit says whether each unit or the whole roster draws its order"
        no("assignment", "independence_unit", grain, reason, f"pass one of {', '.join(GRAINS)}")
    return shares


def names(values: object, name: str, *, required: bool) -> tuple[str, ...]:
    """A roster or a list of metric names in text order: each non-empty text, none twice."""
    listed = isinstance(values, Sequence) and not isinstance(values, str | bytes)
    named = listed and all(isinstance(value, str) and value for value in values)
    if not named or len(set(values)) < len(values) or (required and not values):
        reason = f"{name} must be distinct non-empty names"
        no("observation_schedule", name, values, reason, f"pass {name} as a tuple of distinct text")
    return tuple(sorted(values))


@dataclass(frozen=True, slots=True, kw_only=True)
class SwitchbackWindow:
    """The steps of one period: washout, observation, burn-out; carryover discards more (§1.2)."""

    washout_steps: int
    observation_steps: int
    carryover_order: int = 0
    burnout_steps: int = 0

    def __post_init__(self) -> None:
        for name, least in (("washout_steps", 0), ("observation_steps", 1), ("burnout_steps", 0)):
            _set(self, **{name: _whole(name, spelled(getattr(self, name), int), least)})
        _whole("carryover_order", self.carryover_order, 0)
        if self.carryover_order >= self.observation_steps:
            reason = "a carryover order at or past observation_steps leaves no retained step"
            route = "lower carryover_order or add observation steps"
            no("assignment", "carryover_order", self.carryover_order, reason, route)

    @property
    def steps_per_period(self) -> int:
        """Steps in one period, burn-out included."""
        return self.washout_steps + self.observation_steps + self.burnout_steps

    @property
    def retained(self) -> range:
        """The steps whose values enter a period value."""
        start = self.washout_steps
        return range(start + self.carryover_order, start + self.observation_steps)


@dataclass(frozen=True, slots=True, kw_only=True)
class SwitchbackCalendar:
    """When the first step starts and how long a step lasts; the start is kept in UTC (§1.3)."""

    start: datetime
    step: timedelta

    def __post_init__(self) -> None:
        start, step = self.start, self.step
        try:
            start = datetime.fromisoformat(start) if isinstance(start, str) else start
            zoned = isinstance(start, datetime) and start.utcoffset() is not None
            start = start.astimezone(UTC) if zoned else None
        except (ValueError, OverflowError):  # text that does not read, or no such instant in UTC
            start = None
        span = SPAN.fullmatch(step) if isinstance(step, str) else None
        try:
            parts = zip(SPANS, (float(n or 0) for n in span.groups()), strict=True) if span else ()
            step = timedelta(**dict(parts)) if span else step
        except OverflowError:  # a duration past what can be held stays text, refused below
            pass
        if start is None:
            reason = "the calendar start must be a date and time with a time zone"
            route = "pass start such as datetime(2026, 3, 2, 8, tzinfo=UTC) or its ISO text"
            no("assignment", "calendar.start", self.start, reason, route)
        if not isinstance(step, timedelta) or step <= timedelta(0):
            reason = "the calendar step must be a positive duration"
            route = "pass step such as timedelta(hours=1) or the ISO text PT1H"
            no("assignment", "calendar.step", self.step, reason, route)
        _set(self, start=start, step=step)


@dataclass(frozen=True, slots=True, kw_only=True)
class IndependentBernoulliOrder:
    """Each unit-cycle draws its own order: control first with probability_ct."""

    probability_ct: float = 0.5
    scheme: ClassVar[str] = "independent_bernoulli_order"
    independence_unit: ClassVar[str] = "unit_cycle"

    def __post_init__(self) -> None:
        _set(self, probability_ct=_chance("probability_ct", self.probability_ct))


@dataclass(frozen=True, slots=True, kw_only=True)
class SharedScheduleOrder:
    """One order per block for the whole roster: control first with probability_ct."""

    probability_ct: float
    scheme: ClassVar[str] = "shared_schedule"
    independence_unit: ClassVar[str] = "shared_block"

    def __post_init__(self) -> None:
        _set(self, probability_ct=_chance("probability_ct", self.probability_ct))


@dataclass(frozen=True, slots=True, kw_only=True)
class FixedCountOrder:
    """A fixed number of treated periods per cycle: one count, or a count for each treatment arm."""

    treated_periods: int | Mapping[str, int]
    independence_unit: str
    scheme: ClassVar[str] = "fixed_count"

    def __post_init__(self) -> None:
        count = lambda name, value: _whole(name, value, 1)  # noqa: E731
        counts = _shares("treated_periods", self.treated_periods, count, self.independence_unit)
        _set(self, treated_periods=counts)


@dataclass(frozen=True, slots=True, kw_only=True)
class BernoulliWindowOrder:
    """A coin per window: one treated probability, or a probability for each treatment arm."""

    probability_treated: float | Mapping[str, float]
    independence_unit: str
    scheme: ClassVar[str] = "bernoulli_window"

    def __post_init__(self) -> None:
        given = self.probability_treated
        shares = _shares("probability_treated", given, _chance, self.independence_unit)
        _set(self, probability_treated=shares)
        if isinstance(shares, Mapping) and sum(shares[arm] for arm in sorted(shares)) >= 1.0:
            reason = "the treated probabilities must leave the control a positive probability"
            no("assignment", "probability_treated", shares, reason, "make them sum to less than 1")


ORDERS = (IndependentBernoulliOrder, SharedScheduleOrder, FixedCountOrder, BernoulliWindowOrder)


@dataclass(frozen=True, slots=True, kw_only=True)
class SwitchbackAssignment:
    """A switchback: the order law, the window and an optional calendar (§1.1).

    periods_per_cycle is 2 for the paired orders, 1 for a coin per window (both by default), and
    at least 3 for a fixed count, which must leave the control a period.
    """

    periods_per_cycle: int | None = None
    sequence: (
        IndependentBernoulliOrder | SharedScheduleOrder | FixedCountOrder | BernoulliWindowOrder
    )
    window: SwitchbackWindow
    calendar: SwitchbackCalendar | None = None
    kind: ClassVar[str] = "switchback"

    def __post_init__(self) -> None:
        parts = {"sequence": ORDERS, "window": SwitchbackWindow, "calendar": SwitchbackCalendar}
        for name, kinds in parts.items():
            part = getattr(self, name)
            if not isinstance(part, kinds) and (name != "calendar" or part is not None):
                reason = f"{name} is not a switchback {name} declaration"
                no("assignment", name, part, reason, f"build {name} from incr.switchback")
        sequence, coin = self.sequence, isinstance(self.sequence, BernoulliWindowOrder)
        fixed, periods = isinstance(sequence, FixedCountOrder), self.periods_per_cycle
        if periods is None or (periods == 2 and not coin and not fixed):
            periods = 1 if coin else 2  # a paired order takes 2 in any numeric type
        _set(self, periods_per_cycle=_whole("periods_per_cycle", periods, 1))
        if fixed:
            counts = sequence.treated_periods
            treated = sum(counts.values()) if isinstance(counts, Mapping) else counts
            fits = periods >= 3 and treated < periods
            route = "use at least 3 periods and leave the control one; a paired order has 2"
        else:
            fits = periods == (1 if coin else 2)
            route = "omit periods_per_cycle, or use FixedCountOrder for longer cycles"
        if not fits:
            reason = "periods_per_cycle does not fit the order law"
            no("assignment", "periods_per_cycle", periods, reason, route)


@dataclass(frozen=True, slots=True, kw_only=True)
class Randomized:
    """A randomized design: the control label and, unless the law gives it, the allocation."""

    control_group: str
    allocation: Mapping[str, float] | None = None
    mechanism: ClassVar[str] = "randomized"

    def __post_init__(self) -> None:
        if not isinstance(self.control_group, str) or not self.control_group:
            reason = "the control label must be non-empty text"
            route = "pass the control's label in the group column"
            no("identification", "control_group", self.control_group, reason, route)
        given = self.allocation
        if given is not None:
            shares = dict(given) if isinstance(given, Mapping) else {}
            shares = {arm: spelled(share) for arm, share in shares.items()}
            positive = (isinstance(w, float) and 0 < w < math.inf for w in shares.values())
            if not shares or not all(map(_text, shares)) or not all(positive):
                reason = "the allocation maps each arm label to a finite positive share"
                route = "pass such as {'control': 0.5, 'treatment': 0.5}"
                no("identification", "allocation", given, reason, route)
            _set(self, allocation=shares)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class SwitchbackObservationSchedule:
    """The assignment log: one arm per unit, cycle and period, its roster and cycle count (§1.4).

    complete_event_metrics names the feeds known to cover every retained step, where an absent
    row is a zero. The last six fields are set by draw_schedule and None on a supplied log.
    """

    assignments: object = field(repr=False)
    units: tuple[str, ...]
    cycles: int
    complete_event_metrics: tuple[str, ...] = ()
    draw_attempts: int | None = None
    assignment: SwitchbackAssignment | None = None
    identification: Randomized | None = None
    seed: int | None = None
    procedure: str | None = None
    columns: tuple[str, str, str, str] | None = None
    kind: ClassVar[str] = "switchback"

    def __post_init__(self) -> None:
        cycles = self.cycles  # any integer type counts cycles, a numpy integer too
        cycles = int(cycles) if isinstance(cycles, Integral) and cycles is not True else cycles
        complete = names(self.complete_event_metrics, "complete_event_metrics", required=False)
        _set(self, cycles=_whole("cycles", cycles, 1, "observation_schedule"))
        _set(self, units=names(self.units, "units", required=True), complete_event_metrics=complete)


@dataclass(frozen=True, slots=True, kw_only=True)
class UnitCycleTApproximation:
    """The Student-t reference on the unit contributions: the default, declared explicitly."""

    kind: ClassVar[str] = "unit_t_approximation"


@dataclass(frozen=True, slots=True, kw_only=True)
class UnitCycleVarianceEnvelope:
    """A declared bound on the residual variance of a unit's contribution (§4.6)."""

    assignment: SwitchbackAssignment
    metric: str
    control_group: str
    treatment_group: str
    response_meaning: str
    cycles_per_unit: int
    residual_variance_upper: float
    provenance: Mapping[str, str]
    kind: ClassVar[str] = "unit_cycle_residual_variance_v1"
    aggregation: ClassVar[str] = "sum"
    estimand: ClassVar[str] = "mean_unit_retained_window_difference"
    target_population: ClassVar[str] = "independent_unit_population"
    effect_model: ClassVar[str] = "additive_retained_aggregate_shift"

    def __post_init__(self) -> None:
        law, record = self.assignment, self.provenance
        bound = spelled(self.residual_variance_upper)
        _whole("cycles_per_unit", self.cycles_per_unit, 1, "reference")
        independent = isinstance(law, SwitchbackAssignment) and isinstance(
            law.sequence, IndependentBernoulliOrder
        )
        recorded = isinstance(record, Mapping) and set(record) == set(PROVENANCE)
        faults = [
            ("assignment", not independent),
            *((name, not _text(getattr(self, name))) for name in ("metric", "control_group")),
            ("treatment_group", not _text(self.treatment_group)),
            ("treatment_group", self.treatment_group == self.control_group),
            ("response_meaning", self.response_meaning not in MEANINGS),
            ("residual_variance_upper", not isinstance(bound, float) or not 0 <= bound < math.inf),
            ("provenance", not recorded or not all(map(_text, record.values()))),
        ]
        route = (
            "declare an independent-order assignment, distinct non-empty labels, a finite "
            f"non-negative bound, a response_meaning of {MEANINGS}, provenance {PROVENANCE}"
        )
        for name, fault in faults:
            if fault:
                reason = f"the envelope's {name} is invalid"
                no("reference", name, getattr(self, name), reason, route)
        _set(self, residual_variance_upper=bound)


REFERENCES = (UnitCycleTApproximation, UnitCycleVarianceEnvelope)
# The declarations a declaration may hold, each with the constant that tells its kinds apart.
PARTS = {
    "assignment": ((SwitchbackAssignment,), None),
    "sequence": (ORDERS, "scheme"),
    "window": ((SwitchbackWindow,), None),
    "calendar": ((SwitchbackCalendar,), None),
}


def _built(kinds: Sequence[type], given: object, field: str, tag: str | None = None) -> object:
    """A declaration spelled out as a mapping of its fields, built as the kind its `tag` names.

    The mapping may repeat the declaration's constants (`kind`, `scheme` and the like), which
    must then be the declaration's own, and may spell out the declarations it holds the same
    way. The declaration's own checks apply. Anything but a mapping is returned as given.
    """
    if not isinstance(given, Mapping):
        return given
    fields = dict(given)
    for kind in kinds if tag is None else [k for k in kinds if fields.get(tag) == getattr(k, tag)]:
        constants = {n: v for n, v in vars(kind).items() if isinstance(v, str) and n[:1] != "_"}
        if all(fields.pop(name, value) == value for name, value in constants.items()):
            for name in PARTS.keys() & fields.keys():
                fields[name] = _built(
                    PARTS[name][0], fields[name], f"{field}.{name}", PARTS[name][1]
                )
            try:
                return kind(**fields)
            except TypeError:  # a field the declaration does not have, or one it lacks
                break
    reason = "the mapping does not spell out a declaration: its kind, its fields and no other"
    no("reference", field, given, reason, "pass the declaration, or a mapping of all its fields")


def references(given: object) -> dict[str, object]:
    """The contrast_references argument: a reference declaration for each metric it names.

    A reference may be given as a mapping of its fields with its `kind`.
    """
    named = isinstance(given, Mapping) and all(map(_text, given))
    items = given.items() if named else ()
    made = {
        name: _built(REFERENCES, r, f"contrast_references[{name!r}]", "kind") for name, r in items
    }
    if given is not None and not (named and all(isinstance(r, REFERENCES) for r in made.values())):
        reason = "contrast_references maps a metric name to a reference declaration"
        route = "pass such as {'sales': UnitCycleTApproximation()}, or a UnitCycleVarianceEnvelope"
        no("reference", "contrast_references", given, reason, route)
    return made


def declared(assignment: object, identification: object) -> None:
    """Refuse an identification that is not randomized or an assignment that is not a switchback."""
    if not isinstance(identification, Randomized):
        reason = "a switchback is analysed as a randomized design"
        route = "pass identification=Randomized(control_group=..., allocation=...)"
        no("identification", "identification", identification, reason, route)
    if not isinstance(assignment, SwitchbackAssignment):
        route = "pass assignment=SwitchbackAssignment(sequence=..., window=...)"
        no("assignment", "assignment", assignment, "the assignment is not a switchback", route)


def labels_decide(assignment: object, identification: object) -> bool:
    """Whether the treatment label comes from the data: one coin probability, no allocation."""
    declared(assignment, identification)
    shares = getattr(assignment.sequence, "probability_treated", {})
    return identification.allocation is None and not isinstance(shares, Mapping)


def _matches(scheme: str, weights: Mapping, exposure: Mapping, control: str) -> bool:
    """Whether declared weights equal the law's exposure, to the tolerance §1.5 gives each law."""
    treated = {arm: share for arm, share in exposure.items() if arm != control}
    if scheme == "bernoulli_window":
        normal = len(treated) > 1 or weights[control] + sum(treated.values()) == 1.0
        return normal and all(weights[arm] == share for arm, share in treated.items())
    if len(treated) > 1:
        return all(abs(weights[arm] - share) <= math.ulp(share) for arm, share in exposure.items())
    ((treatment, share),) = treated.items()
    if scheme != "fixed_count":
        return weights[control] == weights[treatment] == 0.5
    positive = weights[control] > 0 and weights[treatment] > 0
    either = weights[control] in (exposure[control], 1 - share)
    return positive and either and weights[treatment] in (share, 1 - exposure[control])


def law(assignment: object, identification: object, observed: Collection[str] | None = None) -> Law:
    """The law and its arms as types.Law, after the allocation rule of §1.5.

    `observed` holds the labels seen in the data. It names the treatment of a coin per window
    whose allocation is omitted (see `labels_decide`) and is ignored otherwise.
    """
    from_data = labels_decide(assignment, identification) and observed is not None
    sequence, periods = assignment.sequence, assignment.periods_per_cycle
    control, allocation = identification.control_group, identification.allocation
    shares = getattr(sequence, "treated_periods", getattr(sequence, "probability_treated", 0.5))

    def invalid(reason: str, route: str) -> NoReturn:
        value = {"control": control, "allocation": allocation}
        no("identification", "allocation", value, reason, route)

    if isinstance(shares, Mapping):
        if len(shares) < 2 or control in shares:
            reason = "a per-arm law names two or more treatment arms and never the control"
            invalid(reason, "give one share for a single treatment; the control takes the rest")
        treated = dict(sorted(shares.items()))
    else:
        if from_data:
            others = sorted(set(observed) - {control})
            if len(others) != 1:
                reason = f"the data holds {others} beside the control, not exactly one treatment"
                invalid(reason, "declare the allocation, or fix the labels of the group column")
            allocation = {control: 1 - shares, others[0]: shares}
        if allocation is None or control not in allocation or len(allocation) != 2:
            reason = "the allocation must name the control and exactly one treatment"
            invalid(reason, "pass allocation={control: share, treatment: share}")
        treated = {arm: shares for arm in allocation if arm != control}
    if sequence.scheme == "fixed_count":
        exposure = {arm: count / periods for arm, count in treated.items()}
        exposure[control] = (periods - sum(treated.values())) / periods
    else:
        exposure = {**treated, control: 1 - sum(treated.values())}
    if allocation is not None and not from_data:
        route = f"copy the law's exposure {exposure} without rounding, or omit the allocation"
        if set(allocation) != set(exposure):
            invalid(f"the allocation must name exactly {sorted(exposure)}", route)
        if abs(sum(allocation.values()) - 1) > 1e-12 or not _matches(
            sequence.scheme, allocation, exposure, control
        ):
            invalid("the allocation differs from the law's exposure", route)
    return Law(
        scheme=sequence.scheme,
        shared=sequence.independence_unit == "shared_block",
        periods=periods,
        control=control,
        treatments=tuple(treated),
        probability_ct=getattr(sequence, "probability_ct", None),
        treated_periods=treated if sequence.scheme == "fixed_count" else None,
        probability_treated=treated if sequence.scheme == "bernoulli_window" else None,
    )


def horizon(assignment: SwitchbackAssignment, cycles: int) -> datetime:
    """The end of the last cycle on the calendar; refused when it is not a representable instant."""
    steps = cycles * assignment.periods_per_cycle * assignment.window.steps_per_period
    try:
        return assignment.calendar.start + assignment.calendar.step * steps
    except OverflowError:
        reason = "the calendar horizon ends past the last representable instant"
        no("observation_schedule", "cycles", cycles, reason, "use fewer cycles or a shorter step")


@dataclass(frozen=True, slots=True)
class Optioned:
    """An incr metric with its switchback options; see `metric`."""

    base: Metric
    preferred_direction: str | None = None
    missing: str = "error"


def metric(
    base: Metric, *, preferred_direction: str | None = None, missing: str = "error"
) -> Optioned:
    """Options on an incr metric: the direction a guardrail protects, what an absent row means.

    missing="zero" counts an absent row as zero; it needs a schedule that names the metric in
    complete_event_metrics.
    """
    if not isinstance(base, Metric):
        route = "pass incr.mean(...), incr.ratio(...) or incr.conversion(...)"
        no("metrics", "base", base, "the options apply to an incr metric", route)
    if preferred_direction not in DIRECTIONS:
        reason = "preferred_direction is not one of its options"
        route = "pass 'increase', 'decrease' or 'neutral', or omit it"
        no("invalid_option", "preferred_direction", preferred_direction, reason, route)
    return Optioned(base, preferred_direction, missing)


@dataclass(frozen=True, slots=True)
class Spec:
    """One declared metric: its kind, the columns it reads and its options."""

    name: str
    kind: str
    outcome: str
    denominator: str | None
    forecast: str | None
    direction: str | None
    missing: str


def _spec(entry: Optioned, *, logged: bool) -> Spec:
    """One metric as a spec, after the option refusals of §6."""
    base, columns = entry.base, entry.base.columns
    ratio = base.kind == "ratio"
    if not all(isinstance(column, str) for column in columns):
        reason = "a metric reads columns named by text"
        no("metrics", f"{base.name}.columns", columns, reason, "name each column by its text name")
    if base.kind not in KINDS:
        reason = "a switchback metric is a mean, a conversion or a ratio"
        no("metric", f"{base.name}.kind", base.kind, reason, "declare one of those kinds")
    for option in as_call(base):
        if option not in ("kind", "column", "numerator", "denominator", "name", "covariate"):
            reason = "a switchback does not read this option of a metric"
            no("metric", f"{base.name}.{option}", option, reason, f"declare it without {option}=")
    if entry.missing != "error" and not (entry.missing == "zero" and logged):
        reason = "an absent row can count as zero only under a schedule log"
        route = "pass missing='error', or missing='zero' with a schedule"
        no("metric", f"{base.name}.missing", entry.missing, reason, route)
    if base.adjusted and base.kind != "mean":
        reason = "only a mean can be adjusted by a forecast"
        no("metric", f"{base.name}.covariate", columns[-1], reason, "drop the covariate")
    if ratio and columns[0] == columns[1]:
        reason = "a ratio of a column to itself is identically 1"
        no("metrics", f"{base.name}.columns", columns, reason, "name two different columns")
    direction = entry.preferred_direction if entry.preferred_direction != "neutral" else None
    forecast, denominator = columns[-1] if base.adjusted else None, columns[1] if ratio else None
    return Spec(base.name, base.kind, columns[0], denominator, forecast, direction, entry.missing)


def specs(
    metrics: object, schedule: SwitchbackObservationSchedule | None, *, forecasts: bool
) -> tuple[Spec, ...]:
    """The `metrics` argument as specs, after the metric refusals of §6.

    `forecasts` says whether a forecast table was passed.
    """
    given = []
    if isinstance(metrics, Mapping) and all(kind in KINDS[:2] for kind in metrics.values()):
        given = [Optioned(Metric(name, kind, (name,))) for name, kind in metrics.items()]
    elif isinstance(metrics, list | tuple) and all(
        isinstance(m, Metric | Optioned) for m in metrics
    ):
        given = [m if isinstance(m, Optioned) else Optioned(m) for m in metrics]
    listed = [entry.base.name for entry in given]
    if not given or not all(map(_text, listed)) or len(set(listed)) != len(listed):
        reason = "metrics must be incr metrics with distinct non-blank names, or {column: kind}"
        route = "pass incr.mean/ratio/conversion metrics, or {column: 'mean' or 'conversion'}"
        no("metrics", "metrics", metrics, reason, route)
    out = tuple(_spec(entry, logged=schedule is not None) for entry in given)
    zero = {spec.name for spec in out if spec.missing == "zero"}
    complete = set(schedule.complete_event_metrics) if schedule is not None else set()
    if zero != complete:
        reason = "missing='zero' and complete_event_metrics must name the same metrics"
        route = "declare missing='zero' on exactly the schedule's complete event feeds"
        no("event_coverage", "complete_event_metrics", sorted(zero ^ complete), reason, route)
    adjusted = [spec.name for spec in out if spec.forecast is not None]
    if bool(adjusted) != forecasts:
        reason = "a forecast table is needed exactly when a mean declares a covariate"
        route = "pass pre_assignment_forecasts together with a covariate metric"
        no("forecast", "pre_assignment_forecasts", adjusted, reason, route)
    return out
