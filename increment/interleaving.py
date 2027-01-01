"""Every user saw two rankers' items in one merged list: each user's two values are compared.

`incr.sample_size`, `incr.power` and `incr.mde` size such an experiment from a pilot of it.
"""

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import timedelta
from fractions import Fraction
from functools import partial
from typing import Any, ClassVar, NoReturn

import narwhals as nw
import numpy as np
from narwhals.dependencies import is_ibis_table

from increment.cells import Arms, Cell, Key, Needs, Note, Reading, Row, Test
from increment.closed_form import (
    MOST_LIFT,
    MOST_UNITS,
    NoEffect,
    at_most,
    chance,
    first_float,
    first_whole,
    lift_of,
)
from increment.columns import absent, open_table, read_labels
from increment.compare import Estimate, as_float, joint_row, unavailable
from increment.design import Interleaved, label
from increment.errors import percent, refuse
from increment.metrics import Metric, written
from increment.moments import Moments, centred, covariance, exact_mean, spread
from increment.numerics import root
from increment.pilot import FEWEST, Pilot, raised, settled, skewness, small_pilot
from increment.pilot import centred as about_mean
from increment.planning import Request, check_side, refuse_effect
from increment.reading import limited, source_of
from increment.spec import Spec
from increment.stored import check_table as check_stored
from increment.stored import name_of
from increment.summary import Summary
from increment.table_checks import (
    as_spelled,
    check_present,
    check_present_columns,
    check_table,
    known_control,
)
from increment.tables import Printed, as_call
from increment.unit_table import UnitTable

__all__ = ["Credit", "credit"]


def __dir__() -> list[str]:
    """What a notebook completes: the names that this file offers."""
    return sorted(__all__)


FEW_USERS = 20  # below this many, a t test is noted as an approximation
FEW_WORDS = "so few that intervals can be too narrow and false alarms too frequent"
MERGED = (
    "every user saw both arms in one list: an effect says whose items users chose there, "
    "not what a rollout would change"
)


# Keywords of `analyze` that ask for an analysis a merged list does not have.
UNUSED = ("by", "exposed", "date", "trend", "segment_correction", "segment_fdr")
# Options with no estimate in a merged list, and the value each keeps when it is not given.
OPTIONS = {"covariate_missing": "refuse", "prior": None, "days": None, "method": None}
OUTCOMES = ("credited", "nobody", "no_list", "no_click", "too_late")
CREDIT_NOTES = (
    ("nobody", "on an item of no ranker"),
    ("no_list", "name no shown list"),
    ("no_click", "with no click of their own behind them"),
)
DELAYS = {
    "hour": "within an hour",
    "day": "within a day",
    "week": "within a week",
    "later": "later than a week",
}


def check(spec: Spec) -> None:
    """Refuse what an interleaved experiment does not combine with, before any data is read."""
    for name in UNUSED:
        value = getattr(spec, name)
        if value is not None:
            reason = "an interleaved experiment is read once, as a whole"
            shown = value if isinstance(value, str | float) else getattr(value, "kind", None)
            route = f"without {name}="
            if name == "by":  # leaving it out would answer another question
                route = f"one call for each value of {value!r}, on its rows with the first_picks "
                route += "of those lists, without by="
            refuse("unsupported", field=name, value=shown, route=route, reason=reason)
    for metric in spec.metrics or ():
        _check_metric(metric)


def _check_metric(metric: Metric) -> None:
    call = written(metric)
    if metric.kind not in ("mean", "conversion") or metric.band is not None:
        if metric.kind == "ratio":
            route = f"incr.mean({metric.outcome!r})"
        else:  # the metric's own column may be neither, and an index names its inputs
            route = "incr.mean('<a column of counts>') or incr.conversion('<a yes or no column>')"
        reason = "a merged list compares means and yes or no values"
        refuse("unsupported", field="metrics", value=metric.name, route=route, reason=reason)
    for name, unset in OPTIONS.items():
        if (value := getattr(metric, name)) != unset:
            reason = "a merged list has no estimate with it"
            route, shown = f"{call} without {name}=", getattr(value, "kind", value)
            refuse("unsupported", field=name, value=shown, route=route, reason=reason)
    if metric.covariates:
        reason = "a merged list has no adjustment by a covariate"
        value, route = ", ".join(metric.covariates), f"{call} without covariate="
        refuse("unsupported", field="covariate", value=value, route=route, reason=reason)
    for name in ("margin_lift", "margin_diff"):
        if (value := getattr(metric, name)) is not None:
            reason = "the effect inside one merged list is not the effect of a rollout"
            route = f"{call} without {name}="
            if metric.role == "guardrail":  # a guardrail with no margin is refused by the core
                route += " and without role='guardrail'"
            refuse("unsupported", field=name, value=value, route=route, reason=reason)
    if metric.missing == "skip":
        reason = "a user's two values are compared, so a missing one cannot be left out"
        route = " or ".join(written(metric, f"missing={word!r}") for word in ("zero", "refuse"))
        refuse("unsupported", field="missing", value="skip", route=route, reason=reason)


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class InterleavedBaseline:
    """A pilot of the two rankers: what each user's two values were."""

    metric: Metric
    moments: Moments  # the other ranker's column, then control's
    differ: int | None  # users whose two answers differ, of a yes or no
    pilot: Pilot
    variance: float  # of a user's difference, raised for how few they are

    kind: ClassVar[str] = "interleaved"
    designed: ClassVar[bool] = True  # it is read with a `design=`
    crossed: ClassVar[bool] = True  # every user is in both arms, so a size is a total

    @property
    def average(self) -> float:
        """Control's average."""
        return float(exact_mean(self.moments, 1))

    def __repr__(self) -> str:
        """The two averages and the users they come from."""
        texts = [f"control={self.average:.6g}", f"treatment={exact_mean(self.moments):.6g}"]
        return as_call("InterleavedBaseline", [*texts, f"pilot_units={self.moments.n}"])


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class InterleavedPlan:
    """The users of an interleaved experiment, the lift in the merged list, and the power."""

    n_total: int  # every one of them sees both rankers
    lift: float  # of what users choose in the merged list, not of what a rollout would change
    diff: float  # the same, as treatment less control per user
    power: float
    alpha: float  # the level of this metric's test, after sharing with others
    alternative: str
    pilot_units: int
    notes: tuple[Note, ...] = field(default=(), hash=False)

    def __repr__(self) -> str:
        """What was asked and found."""
        texts = [f"n_total={self.n_total}"]
        texts += [f"lift={self.lift:.4g} ({percent(self.lift)}) in the merged list"]
        texts += [f"power={self.power:.4g}", f"alpha={self.alpha:.4g}"]
        texts += [f"alternative={self.alternative!r}", f"pilot_units={self.pilot_units}"]
        texts += [f"notes={[note.code for note in self.notes]}"] if self.notes else []
        return as_call("InterleavedPlan", texts)


def baseline(data: object, metric: Metric, spec: Spec) -> InterleavedBaseline:
    """The pilot that sizes an interleaved experiment: a table that `analyze` would read."""
    _, _, _, _, tables = _tables(data, spec)
    metric = spec.metrics[0]
    found = _metrics((metric,), tables)[0][metric.name]
    if found is None:
        route = "data=<a pilot whose values are whole numbers> or incr.conversion('<a yes or no>')"
        _refuse_pilot(metric, "a merged list is sized from counts and yes or no values", route)
    both, _, differ = found
    reason = None
    if both.n < FEWEST:
        reason = f"a pilot needs {FEWEST} or more users"
    elif min(exact_mean(both, 0), exact_mean(both, 1)) <= 0:
        reason = "control or the other ranker earned nothing"
    elif not spread(both, [(0, Fraction(1)), (1, Fraction(-1))]):
        reason = "every user's two values differ alike"
    if reason:
        _refuse_pilot(metric, reason, "data=<a pilot with more users or other values>")
    c = float(exact_mean(both, 1))
    control, other = (table.values(None, metric)[metric.outcome] for table in tables)
    score, left = about_mean(control), about_mean(other - control)
    df = settled(c, score, left, skewness(left))
    # The variance of a user's difference as the pilot had it; `raised` allows for how few they are.
    measured = float(spread(both, [(0, Fraction(1)), (1, Fraction(-1))]))
    pilot = Pilot(metric, measured, both.n, df)
    return InterleavedBaseline(metric, both, differ, pilot, raised(measured, both.n - 1))


def _refuse_pilot(metric: Metric, reason: str, route: str) -> NoReturn:
    refuse("out_of_range", field="data", value=metric.name, route=route, reason=reason)


def solve(request: Request) -> InterleavedPlan:
    """The users needed, the power or the smallest lift, by the test that `analyze` runs."""
    base = _check_request(request)
    side, level = request.test.side, request.test.level
    if request.question == "effect":
        lift, users = _smallest_lift(base, request), request.n_total
    else:
        lift = _lift(base, request)
        users = request.n_total if request.question == "power" else _users(base, request, lift)
    return InterleavedPlan(
        n_total=users,
        lift=lift,
        diff=lift * base.average,
        power=_power(base, request.test, lift, users),
        alpha=level,
        alternative=side,
        pilot_units=base.moments.n,
        notes=small_pilot(base),
    )


def _check_request(request: Request) -> InterleavedBaseline:
    """The pilot, once the question and the spec fit an experiment in which users see both."""
    base, spec = request.baseline, request.spec
    if not isinstance(base, InterleavedBaseline):
        metric = "incr.mean('<column>')" if request.metric is None else repr(request.metric)
        route = "baseline=incr.Baseline.from_data(<a pilot: a row per user and ranker>, "
        route += f"{metric}, unit=, arm=, control=, design=incr.Interleaved())"
        reason = "an interleaved experiment is sized from a pilot of each user's two values"
        refuse("conflicting_option", field="baseline", value=base, route=route, reason=reason)
    if spec.design.kind != base.kind:
        if "design" in spec.declared:
            reason, route = "the baseline is of merged lists", "spec.replace(design=None)"
            value = spec.design.kind
            refuse("conflicting_option", field="design", value=value, route=route, reason=reason)
        spec.replace(design=Interleaved())  # refuses what merged lists do not combine with
    if request.n_total is None:
        for name in ("n_control", "n_treatment"):
            if (value := getattr(request, name)) is not None:
                reason, route = "every user is in both", "n_total=<users>"
                refuse("unsupported", field=name, value=value, route=route, reason=reason)
    if request.share != 0.5 or request.others:
        reason, route = "every user is in both", "without allocation="
        if request.question != "size":
            route += ", with n_total=<users>"
        value = request.share
        refuse("unsupported", field="allocation", value=value, route=route, reason=reason)
    return base


def _lift(base: InterleavedBaseline, request: Request) -> float:
    """The lift asked about; a yes or no cannot pass a rate of 1."""
    lift, average = request.lift, base.average
    if lift > MOST_LIFT:  # only from `diff=`: the core bounds a `lift=` itself
        route = f"diff=<at most {at_most(MOST_LIFT * average)}>"
        reason = f"a lift is planned up to {MOST_LIFT:g} times control's average"
        refuse("out_of_range", field="diff", value=lift * average, route=route, reason=reason)
    if base.differ is not None and exact_mean(base.moments, 1) * (1 + Fraction(repr(lift))) > 1:
        route = f"lift=<at most {at_most(lift_of(1.0 - average, average))}>"
        reason = "the rate would be above 1"
        refuse("out_of_range", field="lift", value=lift, route=route, reason=reason)
    return lift


def _variance(base: InterleavedBaseline, lift: float) -> float:
    """The variance of a user's difference under a lift of control's average, before it is raised."""
    both = base.moments
    t, c = exact_mean(both, 0), exact_mean(both, 1)
    if base.differ is not None:  # at least the share who differ must change an answer to move it
        diff = lift * float(c)
        changing = base.differ / both.n + abs(diff - float(t - c))
        return max(min(1.0, changing) - diff * diff, 0.0)

    def at(one: float) -> Fraction:  # the pilot's own lift is taken out and `one` put in
        g = (1 + Fraction(one)) * c / t
        fewer = max(g * (1 - g), 0) * t  # each click is kept with chance g, which adds noise
        return spread(both, [(0, g), (1, Fraction(-1))]) + fewer

    return float(max(at(lift), at(0.0)))  # a decrease keeps the spread


def _power(base: InterleavedBaseline, test: Test, lift: float, users: int) -> float:
    """The chance that the paired t test rejects."""
    diff = lift * base.average
    if not diff:
        return test.level
    variance = _variance(base, lift) * raised(1.0, base.moments.n - 1)
    away = diff * math.sqrt(users / variance) if variance else math.copysign(math.inf, diff)
    return chance(away, test, users - 1)


def _users(base: InterleavedBaseline, request: Request, lift: float) -> int:
    """The fewest users with the power asked for."""
    check_side(request.test, lift, lift)

    def enough(users: int) -> bool:
        return _power(base, request.test, lift, users) >= request.power

    found = first_whole(enough, 2, 2, MOST_UNITS)
    if found is None:
        route = "lift=<one further from 0> or power=<a lower one>"
        reason = f"no experiment of up to {MOST_UNITS:.0e} users finds it"
        refuse("out_of_range", field="lift", value=lift, route=route, reason=reason)
    return found


def _smallest_lift(base: InterleavedBaseline, request: Request) -> float:
    """The smallest lift found as often as asked: an increase, unless the test looks down."""
    test, users = request.test, request.n_total

    def found(lift: float) -> bool:
        return _power(base, test, lift, users) >= request.power

    if found(0.0):
        refuse_effect(request, NoEffect("at_or_below_null_power", reached=test.level))
    if test.side == "less":
        farthest = math.nextafter(-1.0, 0.0)
    elif base.differ is not None:
        farthest = min(lift_of(1.0 - base.average, base.average), MOST_LIFT)
    else:
        farthest = MOST_LIFT
    # Outwards in steps of a tenth: noise can outgrow the lift, so the farthest may not pass.
    tried = [farthest * 0.9**step for step in reversed(range(300))]
    passing = next(filter(found, tried), None)
    if passing is None:
        reached = max(_power(base, test, one, users) for one in tried)
        refuse_effect(request, NoEffect("unattainable", reached=reached))
    return first_float(0.0, passing, found)


def sql(data: object, spec: Spec) -> str:
    """The statement that `read` sends for a warehouse table."""
    return str(_stored(data, spec).compile())


def read(data: object, spec: Spec, needs: Mapping[str, Needs]) -> Reading:
    """The table of one row per user and ranker, as each metric's two values per user."""
    frame, source, (control, other), picks, tables = _tables(data, spec)
    control_table, other_table = tables
    n = len(control_table.arm)
    both, notes = _metrics(spec.metrics, tables)
    if 2 <= n < FEW_USERS:  # the t tests are approximations there, whatever the metric
        few = f"tests are t approximations on {n} users: {FEW_WORDS}"
        notes.insert(0, Note("approximate_t", few))
    return Reading(
        metrics=spec.metrics,
        control=control,
        arms=_arms(control, other, n, picks),
        moments={},
        backend=None if source else str(frame.implementation),
        source=source,
        payload=both,
        notes=(
            Note("merged_lists", MERGED),
            Note("first_picks", _first_picks_message(control, other, picks)),
            *notes,
        ),
    )


def _tables(
    data: object, spec: Spec
) -> tuple[Any, str | None, tuple[str, str], dict[str, int] | None, tuple[UnitTable, UnitTable]]:
    """The table, checked: its frame, what it was read from if stored, control and the other
    ranker, their first picks, and each ranker's values over all users.
    """
    names = spec.names()
    unit, arm = _named_unit(spec), names["arm"]
    word = source_of(data)
    if word == "ibis":
        frame = open_table(_stored(data, spec).to_pyarrow())
        source = f"{name_of(data)} ({len(frame)} rows)"
    else:
        if isinstance(data, Summary) or word is not None:
            route = "data=<the table of credit per user and ranker>"
            reason = "it does not hold one row per user and ranker"
            refuse(
                "unsupported", field="data", value=type(data).__name__, route=route, reason=reason
            )
        frame, source = open_table(data), None
        check_present_columns(frame.columns, {"unit": unit, "arm": arm}, (), spec.metrics)
    check_present(frame, {"arm": arm}, "arm")
    labels = read_labels(frame[arm])
    control = known_control(label(names["control"]), labels, arm)
    if len(labels) < 2:
        route = "data=<the table with the rows of both rankers>"
        refuse(
            "too_few_arms",
            field="arm",
            value=control,
            route=route,
            reason="a ranker has no rows",
            details={"rows": len(frame)},
        )
    if len(labels) > 2:
        route = "data=<a table of two rankers>"
        reason = "a merged list places the items of two rankers"
        refuse("unsupported", field="arm", value=len(labels), route=route, reason=reason)
    (other,) = (text for text in labels if text != control)
    keyed = frame.filter(~absent(frame[unit]))  # a missing id is refused where the rows are checked
    if repeated := len(keyed) - len(keyed.unique(subset=[unit, arm])):
        route = "data=<one row per user and ranker: add a user's rows up for each ranker first>"
        reason = "a user has two rows for one ranker"
        refuse(
            "duplicate_units",
            field="unit",
            value=unit,
            route=route,
            reason=reason,
            details={"repeated_rows": repeated},
        )
    given = spec.design.first_picks
    picks = None if given is None else {as_spelled(t, labels): n for t, n in given.items()}
    if picks is not None and set(picks) != set(labels):  # a spelling two labels share drops one
        lacking = sorted(set(picks) - set(labels)) or sorted(set(labels) - set(picks))
        route = f"first_picks={{{control!r}: <pairs>, {other!r}: <pairs>}}"
        reason = "first_picks names each ranker of the table once, and no other"
        refuse("undeclared_arm", field="first_picks", value=lacking[0], route=route, reason=reason)

    tables = {
        text: check_table(
            frame.filter(nw.col(arm) == value), spec, {}, (), control=None, words=("zero",)
        )
        for text, value in labels.items()
    }
    both = _completed(tables[control], tables[other])
    return frame, source, (control, other), picks, both


def _named_unit(spec: Spec) -> str:
    """The column of user ids: each user's two values are compared, so it is needed."""
    unit = spec.names()["unit"]
    if unit is None:
        route, reason = "unit='<the column of user ids>'", "each user's two values are compared"
        refuse("missing_option", field="unit", value=None, route=route, reason=reason)
    return unit


def _stored(data: object, spec: Spec) -> Any:
    """The stored table with the columns `read` needs, checked as `read` checks a dataframe."""
    unit, arm = _named_unit(spec), spec.names()["arm"]
    check_stored("data", data)
    check_present_columns(data.columns, {"unit": unit, "arm": arm}, (), spec.metrics)
    columns = [unit, arm, *(c for metric in spec.metrics for c in metric.columns)]
    return data.select(*dict.fromkeys(columns))


def _completed(control: UnitTable, other: UnitTable) -> tuple[UnitTable, UnitTable]:
    """Both rankers' tables over the users of either, in one order. A user with no row for a
    ranker has 0 there, before any limit: a written 0 and an absent row are the same to a limit.
    """
    place: dict[object, int] = {}
    at = {
        role: np.array([place.setdefault(user, len(place)) for user in table.units(None, None).id])
        for role, table in (("control", control), ("treatment", other))
    }
    size = len(place)

    def completed(role: str, table: UnitTable) -> UnitTable:
        numbers = {}
        for name, column in table.numbers.items():
            full = np.zeros(size)
            full[at[role]] = column
            numbers[name] = full
        return replace(table, numbers=numbers, arm=np.zeros(size, dtype=np.int64))

    return completed("control", control), completed("treatment", other)


def _metrics(
    metrics: Sequence[Metric], tables: tuple[UnitTable, UnitTable]
) -> tuple[dict[str, Any], list[Note]]:
    """Each metric's centred columns, successes and users who differ, and the notes on its caps."""
    control_table, other_table = tables
    both: dict[str, Any] = {}
    notes: list[Note] = []
    for metric in metrics:
        columns = {
            "treatment": other_table.values(None, metric)[metric.outcome],
            "control": control_table.values(None, metric)[metric.outcome],
        }
        new, current = columns["treatment"], columns["control"]
        successes, differ = None, None
        if metric.kind == "conversion":
            successes = int(current.sum()), int(new.sum())
            differ = int(np.count_nonzero(new != current))
        given = [table.columns(metric)[metric.outcome] for table in tables]  # before any `cap=`
        if metric.kind == "mean" and any(np.any(v != np.floor(v)) for v in given):
            both[metric.name] = None  # without numbers, so no note on values a limit moved
            continue
        # Without a limit too: it refuses values whose squares no float holds.
        sums = [pair for table in tables for pair in table.moments([metric], None).items()]
        if metric.cap is not None or metric.floor is not None:
            notes += limited(metric, sums, clustered=False)
        both[metric.name] = centred(columns), successes, differ
    return both, notes


def _arms(control: str, other: str, n: int, picks: Mapping[str, int] | None) -> Arms:
    """Each ranker's units: all users, or the first-pick counts when they were given."""
    return Arms(
        units={arm: n if picks is None else picks[arm] for arm in (control, other)},
        shares={control: 1.0, other: 1.0},
        scheme="independent",
        unchecked="not_counted" if picks is None else None,
    )


def _first_picks_message(control: str, other: str, picks: Mapping[str, int] | None) -> str:
    if picks is None:
        return (
            "first_picks= was not given, so nothing shows that the merge was fair, and no "
            "verdict can be pass"
        )
    if not any(picks.values()):
        return "first_picks= counts no competing pair, so no verdict can be pass"
    counts = ", ".join(f"{arm} {picks[arm]:,}" for arm in (control, other))
    return (
        "the arm sizes are the competing pairs in which each arm's item was placed first: "
        f"{counts}; a fair merge gives each about half"
    )


def cells(reading: Reading, metric: Metric | None, spec: Spec) -> list[Cell]:
    """A metric's one comparison, of the other ranker with control."""
    if metric is None:
        return []
    (other,) = (arm for arm in reading.arms.units if arm != reading.control)
    key, found = Key(metric.name, other), reading.payload[metric.name]
    if found is None:
        return [unavailable(key, "not_a_count")]
    both, successes, differ = found  # both holds treatment's column, then control's
    n = both.n
    if n < 2:
        return [unavailable(key, "too_few_units")]
    t, c = exact_mean(both, 0), exact_mean(both, 1)
    change = t - c
    var_change = spread(both, [(0, Fraction(1)), (1, Fraction(-1))]) / n
    var_base = Fraction(covariance(both, 1, 1)) / n
    cov = (Fraction(covariance(both, 0, 1)) - Fraction(covariance(both, 1, 1))) / n
    if not var_change:  # every unit differs alike: no error to test against, whatever control's is
        var_base = cov = Fraction(0)
    joint = change, c, var_change, var_base, cov
    diff = Estimate(as_float(change), root(var_change) or 0.0, n - 1)
    known = Row(
        key=key,
        method="fieller",
        n_control=n,
        n_treatment=n,
        control=float(c),
        treatment=float(t),
        successes=successes,
    )
    notes: tuple[Note, ...] = ()
    if var_change and differ is not None and differ < FEW_USERS:  # no spread: nothing to test
        users = "1 user" if differ == 1 else f"the {differ} users"
        message = f"the test of {key.metric} rests on {users} whose two values differ: {FEW_WORDS}"
        notes = (Note("approximate_t", message, key.metric),)
    cut = partial(joint_row, known, joint, float(n - 1), diff, on_diff="paired_t")
    return [Cell(key, partial(_tested, cut, spread_in_change=bool(var_change)), notes=notes)]


def _tested(cut: Callable[[Test], Row], test: Test, *, spread_in_change: bool) -> Row:
    """The row of `cut` with the p-value of the difference, so that no answer hangs on which ranker
    is control. The difference is shown too where the lift cannot decide: it has no error (one
    ranker's values are a multiple of the other's) or no two ends.
    """
    row = cut(test)
    if not spread_in_change:
        return row
    on_diff = cut(replace(test, scale="diff"))
    if row.p_value is None or row.reason == "disconnected_interval":
        return replace(on_diff, reason=row.reason)
    return replace(row, p_value=on_diff.p_value)


@dataclass(frozen=True, repr=False)
class Credit(Printed):
    """Each user's events under each of the two rankers, with what no ranker earned."""

    frame: Any
    first_picks: Mapping[str, int]
    users: int
    lists_left_out: int
    counts: Mapping[str, Mapping[str, int]]
    delays: Mapping[str, Mapping[str, int]]
    within: timedelta | None  # the limit the printed text names; the counts hold the rest

    def to_frame(self) -> Any:
        """One row per user and ranker, in the library of `shown`; of a warehouse, in memory."""
        return self.frame

    def _parts(self) -> Iterable[str]:
        picks = ", ".join(f"{name} {n}" for name, n in self.first_picks.items()) or "none"
        pairs = sum(self.first_picks.values())
        yield f"{self.users} users with a competing pair, {pairs} pairs; first picks: {picks}"
        if self.lists_left_out:
            yield (
                f"{self.lists_left_out} lists left out: an item in them is logged two ways,"
                " or two items in one place"
            )
        for name, tally in self.counts.items():
            notes = [f"{tally[key]} {text}" for key, text in CREDIT_NOTES if tally[key]]
            if tally["too_late"]:
                late = f"{tally['too_late']} more than {_span(self.within)} after their click"
                notes.append(late)
            yield "; ".join([f"{name}: {tally['credited']} credited", *notes])
            left = [f"{n} {DELAYS[key]}" for key, n in self.delays.get(name, {}).items() if n]
            if left:
                yield "    after their click: " + ", ".join(left)


def credit(
    shown: object,
    events: Mapping[str, object],
    *,
    unit: str,
    item: str = "item",
    request: str = "request",
    time: str = "time",
    within: timedelta | None = None,
) -> Credit:
    """Each event credited to the ranker of the item it names in the list its request names,
    or an order to the ranker of the click before it; what no ranker earned is counted."""
    names = {"unit": unit, "item": item, "request": request, "time": time}
    first, named, orders = _check_events(shown, events, names, within)
    rows = first.unique()
    doubled = [  # an item logged two ways, or two items in one place
        rows.group_by("unit", "request", one)
        .agg(nw.len().alias("n"))
        .filter(nw.col("n") > 1)
        .select("unit", "request")
        for one in ("item", "position")
    ]
    clashes = nw.concat(doubled, how="vertical").unique().with_columns(clash=nw.lit(True))
    lists_left_out = _scalar(clashes, nw.len())
    kept = rows.join(clashes, on=["unit", "request"], how="left")
    kept = kept.filter(nw.col("clash").is_null()).drop("clash")
    rankers = _rankers(kept)
    paired = kept.filter(~nw.col("pair").is_null())
    frame = _ranker_rows(paired.select("unit").unique(), rankers)
    listed = kept.select("unit", "request", "item", "ranker").with_columns(listed=nw.lit(True))
    counts: dict[str, dict[str, int]] = {}
    delays: dict[str, dict[str, int]] = {}
    found: dict[str, Any] = {}
    for name, data in named.items():
        found[name] = data.join(listed, on=["unit", "request", "item"], how="left")
        frame, counts[name], _ = _count(frame, name, *_by_list(found[name]))
    if orders:
        pool = nw.concat(
            [
                f.select("unit", "item", "time", "request", "ranker", "listed")
                for f in found.values()
            ],
            how="vertical",
        )
        for name, data in orders.items():
            earned, lost = _by_click(pool, data, within)
            frame, counts[name], delays[name] = _count(frame, name, earned, lost)
    out = _collected(frame).sort("unit", "ranker").rename({"unit": unit})
    return Credit(
        frame=out.to_native(),
        first_picks=_first_picks(paired, rankers),
        users=_scalar(paired.select("unit").unique(), nw.len()),
        lists_left_out=lists_left_out,
        counts=counts,
        delays=delays,
        within=within,
    )


def _check_events(
    shown: object, events: Mapping[str, object], names: Mapping[str, str], within: timedelta | None
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Refuses what `credit` cannot read; returns the tables under the fixed names."""
    unit, item, request, time = names["unit"], names["item"], names["request"], names["time"]
    if not isinstance(events, Mapping) or not events:
        refuse("invalid_option", field="events", value=events, route='events={"clicks": clicks}')
    for name in events:
        if name in (unit, "unit", "ranker"):
            route = f"events={{'clicks': clicks}} named other than {name!r}"
            reason = f"{name!r} is an output column"
            refuse("invalid_option", field="events", value=name, route=route, reason=reason)
    first = _lazy(shown, "shown")
    tables = {name: _lazy(data, "events") for name, data in events.items()}
    libraries = {str(frame.implementation) for frame in (first, *tables.values())}
    if len(libraries) > 1:
        route = f"events=<tables in the library of shown, {first.implementation}>"
        refuse("conflicting_option", field="events", value=sorted(libraries), route=route)
    shown_columns = first.collect_schema().names()
    if item not in shown_columns and "items" in shown_columns:
        route = "shown=<one row per item, logged by merged.rows()>"
        refuse("unknown_column", field="item", value=item, allowed=shown_columns, route=route)
    shown_roles = {"unit": unit, "request": request, "item": item}
    shown_roles |= {role: role for role in ("position", "ranker", "pair")}
    check_present_columns(shown_columns, shown_roles, (), ())
    if within is not None and (not isinstance(within, timedelta) or within <= timedelta(0)):
        route = "within=datetime.timedelta(days=7)"
        refuse("invalid_option", field="within", value=within, route=route)
    named = {n: f for n, f in tables.items() if request in f.collect_schema().names()}
    orders = {n: f for n, f in tables.items() if n not in named}
    if not named:
        route = f"events={{'clicks': <a table with the {request!r} column>, ...}}"
        refuse("unsupported", field="events", value=sorted(orders), route=route)
    if within is not None and not orders:
        refuse("conflicting_option", field="within", value=within, route="without within=")
    for name, frame in tables.items():
        columns = frame.collect_schema().names()
        wanted = {"unit": unit, "item": item, **({"request": request} if name in named else {})}
        check_present_columns(columns, wanted, (), ())
        if orders and time not in columns:
            route = f"events[{name!r}]=<a table with the {time!r} column>"
            reason = f"a table with no {request!r} column is given, so every table needs {time!r}"
            refuse(
                "unknown_column",
                field="time",
                value=time,
                allowed=columns,
                route=route,
                reason=reason,
            )
        for role in (unit, item, *([request] if name in named else [])):
            one, other = _kind(frame, role), _kind(first, role)
            if one != other:
                reason = f"{role!r} is {one} in {name!r} and {other} in shown"
                route = (
                    f"events[{name!r}]=<the table with {role!r} cast to the type it has in shown>"
                )
                refuse("conflicting_option", field="events", value=role, route=route, reason=reason)
    if orders:
        _check_times(tables, time)
    for role, column in ((unit, "unit"), (request, "request"), (item, "item")):
        if not _collected(first.filter(nw.col(role).is_null()).head(1)).is_empty():
            route = f"shown=<the table without the rows where {role!r} is empty>"
            refuse("missing_values", field="shown", value=column, route=route)
    fixed = {"unit": unit, "request": request, "item": item}
    shown_fixed = _fixed(
        first, {**fixed, "position": "position", "ranker": "ranker", "pair": "pair"}
    )
    named_columns = {**fixed, **({"time": time} if orders else {})}
    orders_columns = {"unit": unit, "item": item, "time": time}
    return (
        shown_fixed,
        {n: _fixed(f, named_columns) for n, f in named.items()},
        {n: _fixed(f, orders_columns) for n, f in orders.items()},
    )


def _check_times(tables: Mapping[str, Any], time: str) -> None:
    """Refuses times that cannot be compared from one table to the next."""
    kinds = {}
    for name, frame in tables.items():
        dtype = frame.collect_schema()[time]
        if dtype != nw.Date and not isinstance(dtype, nw.Datetime):
            route = f"events[{name!r}]=<the table with {time!r} cast to a datetime, in its library>"
            refuse("invalid_times", field="events", value=name, route=route)
        kinds[name] = _moment(dtype)
    first_kind = next(iter(kinds.values()))
    for name, kind in kinds.items():
        if kind != first_kind:
            route = f"events[{name!r}]=<a table whose {time!r} is {first_kind}>"
            refuse("conflicting_option", field="events", value=time, route=route)


def _fixed(frame: Any, columns: Mapping[str, str]) -> Any:
    """The columns a reader needs under fixed names, and every kind of text as one, to be joined; a
    date is midnight, so it compares as one."""
    frame = frame.select([nw.col(user).alias(fixed) for fixed, user in columns.items()])
    texts = [one for one in columns if _kind(frame, one) == "text"]
    frame = frame.with_columns(nw.col(one).cast(nw.String) for one in texts) if texts else frame
    if "time" in columns:
        dtype = frame.collect_schema()["time"]
        zone = None if dtype == nw.Date else dtype.time_zone
        frame = frame.with_columns(nw.col("time").cast(nw.Datetime("us", zone)))
    return frame


def _moment(dtype: Any) -> str:
    """What a time column holds, in words a route can name."""
    if dtype == nw.Date:
        return "a date"
    return f"a datetime in {dtype.time_zone}" if dtype.time_zone else "a datetime with no zone"


def _rankers(kept: Any) -> list[str]:
    """The rankers of the kept lists, which a user sees two of at most."""
    rankers = sorted(_collected(kept.select("ranker").drop_nulls().unique()).get_column("ranker"))
    if len(rankers) > 2:
        route = "shown=<a table with two rankers>"
        refuse("unsupported", field="shown", value=rankers, route=route, reason="a user sees two")
    return rankers


def _first_picks(paired: Any, rankers: list[str]) -> dict[str, int]:
    """Each ranker's count of the pairs in which its item was placed first."""
    lowest = paired.group_by("unit", "request", "pair").agg(nw.col("position").min())
    picked = paired.join(lowest, on=["unit", "request", "pair", "position"], how="inner")
    picks = _tally(picked.filter(~nw.col("ranker").is_null()), "ranker")
    return {name: picks.get(name, 0) for name in rankers}


def _ranker_rows(units: Any, rankers: list[str]) -> Any:
    """One row per user and ranker, which the counts are added to."""
    parts = [units.with_columns(nw.lit(name).alias("ranker")) for name in rankers]
    if not parts:
        parts = [units.with_columns(nw.lit(None, dtype=nw.String).alias("ranker")).head(0)]
    return nw.concat(parts, how="vertical")


def _by_list(events: Any) -> tuple[Any, dict[str, int]]:
    """The events that name a kept list, and the count of those that do not."""
    missing = nw.col("listed").is_null()
    return events.filter(~missing), {"no_list": _scalar(events.filter(missing), nw.len())}


def _by_click(pool: Any, orders: Any, within: timedelta | None) -> tuple[Any, dict[str, int]]:
    """Each order follows the last click on its item at or before it, in a shown list or not, unless
    two lists have that click. Past `within` it is too late. A click has its earliest order alone."""
    clicks = (  # no n_unique: PostgreSQL cannot compile it
        pool.unique(subset=["unit", "item", "time", "request"])
        .group_by("unit", "item", "time")
        .agg(nw.len().alias("lists"), nw.col("ranker").max(), nw.col("listed").max())
        .rename({"time": "click"})
    )
    cand = orders.select("unit", "item", "time").join(clicks, on=["unit", "item"], how="inner")
    cand = cand.filter(nw.col("click") <= nw.col("time"))
    latest = cand.group_by("unit", "item", "time").agg(nw.col("click").max())
    followed = cand.join(latest, on=["unit", "item", "time", "click"], how="inner")
    followed = followed.filter(nw.col("lists") == 1)
    missing = nw.col("listed").is_null()
    lost = {"no_list": _scalar(followed.filter(missing), nw.len()), "too_late": 0}
    followed = followed.filter(~missing)
    if within is not None:
        over = nw.col("time") > nw.col("click") + within
        lost["too_late"] = _scalar(followed.filter(over), nw.len())
        followed = followed.filter(~over)
    earned = followed.group_by("unit", "item", "click").agg(
        nw.col("time").min(), nw.col("ranker").max()
    )
    lost["no_click"] = _scalar(orders, nw.len()) - _scalar(earned, nw.len()) - sum(lost.values())
    return earned.select("unit", "ranker", "click", "time"), lost


def _count(
    frame: Any, name: str, earned: Any, lost: Mapping[str, int]
) -> tuple[Any, dict[str, int], dict[str, int]]:
    """One table's outcomes, delays and frame column, per user and ranker."""
    status = nw.when(nw.col("ranker").is_null()).then(nw.lit("nobody"))
    tally = _tally(
        earned.with_columns(status.otherwise(nw.lit("credited")).alias("status")), "status"
    )
    counts = {key: tally.get(key, 0) + lost.get(key, 0) for key in OUTCOMES}
    ranked = earned.filter(~nw.col("ranker").is_null())
    delays: dict[str, int] = {}
    if "click" in earned.collect_schema().names():
        first, click = nw.col("time"), nw.col("click")
        bucket = (
            nw.when(first <= click + timedelta(hours=1))
            .then(nw.lit("hour"))
            .when(first <= click + timedelta(days=1))
            .then(nw.lit("day"))
            .when(first <= click + timedelta(weeks=1))
            .then(nw.lit("week"))
            .otherwise(nw.lit("later"))
        )
        timed = _tally(ranked.with_columns(bucket.alias("bucket")), "bucket")
        delays = {key: timed.get(key, 0) for key in DELAYS}
    per = ranked.group_by("unit", "ranker").agg(nw.len().alias(name))
    frame = frame.join(per, on=["unit", "ranker"], how="left")
    return frame.with_columns(nw.col(name).fill_null(0)), counts, delays


def _lazy(data: object, field: str) -> Any:
    """The table as narwhals: lazy for a warehouse table, eager otherwise."""
    return nw.from_native(data) if is_ibis_table(data) else open_table(data, field)


def _collected(frame: Any) -> nw.DataFrame:
    """The frame in memory, also of a warehouse table."""
    return frame.collect() if isinstance(frame, nw.LazyFrame) else frame


def _kind(frame: Any, column: str) -> str:
    """What a column holds, in words: two columns are joined only where these agree."""
    dtype = frame.collect_schema()[column]
    if dtype in (nw.String, nw.Categorical, nw.Enum):
        return "text"
    # A pandas column of whole numbers with a gap is one of decimals, which pandas joins as well.
    whole = dtype.is_integer() or (dtype.is_numeric() and frame.implementation.is_pandas())
    return "a whole number" if whole else str(dtype)


def _tally(frame: Any, key: str) -> dict[object, int]:
    """Each value of a key column with the count of its rows, as a dict."""
    found = _collected(frame.group_by(key).agg(nw.len().alias("n")))
    return dict(zip(found.get_column(key).to_list(), found.get_column("n").to_list(), strict=True))


def _scalar(frame: Any, expr: nw.Expr) -> int:
    """One number of a lazy frame, read into memory."""
    found = _collected(frame.select(expr.alias("value")))
    return int(found.get_column("value").to_list()[0] or 0)


def _span(span: timedelta) -> str:
    """A span in the largest whole unit that names it: days, hours, minutes, then seconds."""
    seconds = span.total_seconds()
    for unit, size in (("day", 86400), ("hour", 3600), ("minute", 60)):
        if seconds % size == 0:
            count = int(seconds // size)
            return f"{count} {unit}{'' if count == 1 else 's'}"
    return f"{seconds:g} second{'' if seconds == 1 else 's'}"
