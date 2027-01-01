"""Is the data behind an experiment in order: the arms' sizes, day by day too, and a trigger's.

The test that holds however often it is looked at is `sample_ratio.py`'s; here are the places it is
asked from besides an analysis. Section numbers are those of docs/development/methods/srm_health.md.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, Unpack

import narwhals as nw
import numpy as np
from scipy import special

from increment import _units
from increment.cells import Arms, Day, Needs, Reading, Trigger
from increment.columns import absent, behind, missing, open_table, spelling_route
from increment.days import EPOCH, day_labels, entry_line
from increment.design import Randomized, in_order, label
from increment.errors import check_alpha, refuse
from increment.reading import read, source_of, summary_of
from increment.sample_ratio import ALPHA, check_arms, evidence_by_day, found_at
from increment.sample_ratio import REASONS as UNTESTED
from increment.segments import split
from increment.spec import Given, Spec, unmeasured
from increment.summary import Summary
from increment.table_checks import check_table
from increment.tables import Piece, Printed, as_frame, as_text
from increment.words import ELSEWHERE, FINDINGS

__all__ = ["Check", "Health", "arm_sizes", "by_day", "check"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


MOST = 2**53  # units a count may hold: beyond it a float skips whole numbers
SPARSE = 5  # planned units in an arm below which the test of a single look is only rough
REASONS = UNTESTED | {  # the words of `Check.reason`
    "no_first_picks": "no competing pair was counted: give first_picks=, the pairs in which each "
    "ranker's item was placed first",
    "sparse_arms": f"an arm was planned fewer than {SPARSE} units, so the p-value is only rough",
    "not_recorded": "the source cannot tell, such as a table without unit=",
    "not_dated": "no day of entry could be read, so only the arm sizes in all were checked",
    "no_trigger": "no trigger was declared",
    "silent_arm": "the trigger fires in some arms only, so it is part of the treatment",
    "not_certified": "the source does not say through when its events are complete",
}
NOTHING_PLANNED = ("observational", "fixed_by_design")  # no question, rather than no answer
SAYS = FINDINGS | ELSEWHERE  # the sentence of each finding


@dataclass(frozen=True, slots=True)
class Check:
    """One question about the data, and its answer."""

    check: str  # what was asked, such as "arm_sizes"
    finding: str
    # "consistent" or "mismatch" when it was tested; "described": nothing was tested, this is what
    # was seen; "warning": something is there that should not be; "unavailable": the question
    # stands and cannot be answered; "not_asked": nothing declared raises it
    p_value: float | None = None
    reason: str | None = (
        None  # why it is "unavailable", "not_asked" or a "warning", or what a test leaves open
    )
    segment: str | None = None
    metric: str | None = None
    feed: str | None = None  # the source of events it is about
    details: Mapping[str, object] = field(default_factory=dict)  # the numbers behind it

    def __repr__(self) -> str:
        why = f" ({REASONS.get(self.reason, self.reason)})" if self.reason else ""
        numbers = _numbers(self)
        says = SAYS[self.finding]
        if self.finding == "consistent" and self.check not in ("arm_sizes", "triggered_arm_sizes"):
            says = "none found"
        return f"{_about(self)}: {says}{why}" + (f"; {numbers}" if numbers else "")


@dataclass(frozen=True, slots=True)
class DayRow:
    """One arm on one day of enrollment, with the test of the arm sizes on this day or before."""

    date: Day
    arm: str
    units: int  # that day's
    units_so_far: int
    share: float | None  # of the units so far; None while there are none
    share_lower: float | None
    share_upper: float | None
    confidence: float  # of the interval of the share
    planned: float | None  # the arm's planned share; None: not declared
    p_value: float | None
    finding: str
    reason: str | None


@dataclass(frozen=True, slots=True, repr=False)
class Health(Printed):
    """The answers, as rows."""

    rows: tuple[Check, ...] | tuple[DayRow, ...]
    backend: str | None = None  # the library the data came in

    def to_frame(self, backend: str | None = None) -> Any:
        """The rows as a dataframe, in the data's own library unless `backend` names another."""
        return as_frame(self.rows, self._names(), backend or self.backend)

    def _names(self) -> list[str]:
        if self.rows and isinstance(self.rows[0], DayRow):
            return list(DayRow.__dataclass_fields__)
        about = ("segment", "metric", "feed")
        used = [name for name in about if any(getattr(row, name) for row in self.rows)]
        return ["check", *used, "finding", "p_value", "reason"]

    def _parts(self) -> list[Piece]:
        said = dict.fromkeys(row.reason for row in self.rows if row.reason)
        remarks = [f"{reason}: {REASONS[reason]}" for reason in said]
        counts = [_counted(row) for row in self.rows if isinstance(row, Check)]
        return [as_text(self.rows, self._names()), *filter(None, counts), *remarks]


def _counted(row: Check) -> str | None:
    """The numbers behind a "mismatch" or a "warning", as one line."""
    if row.finding not in ("mismatch", "warning") or not (numbers := _numbers(row)):
        return None
    return f"{_about(row)}: {numbers}"


def _about(row: Check) -> str:
    return " ".join(filter(None, (row.check, row.segment, row.metric, row.feed)))


def _numbers(row: Check) -> str | None:
    """The numbers a check holds, as a phrase."""
    held = row.details
    if "rates" in held:
        rates = (f"{arm} {rate:.3g}" for arm, rate in held["rates"].items())
        return f"the trigger fired for this share of {', '.join(rates)}"
    if held.get("planned"):
        grain = next((word for word in ("clusters", "pairs") if word in held), "units")
        counts = ", ".join(f"{arm} {held[grain].get(arm, 0):,}" for arm in held["planned"])
        grain = "competing pairs" if grain == "pairs" else grain
        planned = ", ".join(f"{100.0 * share:.4g}%" for share in held["planned"].values())
        first = f"; {held['plainest']}" if "plainest" in held else ""
        return f"{counts} {grain}; planned {planned}{first}"
    units = held.get("units")
    return f"{units:,} units" if isinstance(units, int) else None


def check(data: object, spec: Spec | None = None, **given: Unpack[Given]) -> Health:
    """Whether the data behind an analysis is in order, before its outcomes are read.

    It takes what `incr.analyze` takes and leaves the metrics unread, so missing outcomes do not
    matter. Only with a trigger are they read, for the last day of their events; leave out
    `metrics=` if they are not in order yet. With `by=` every segment's arms are tested too,
    together at the same chance of a false alarm as one test.
    """
    spec = (spec or Spec()).adding(**given)
    if spec.metrics is None or getattr(data, "trigger", None) is None:
        # Looks are of outcomes: counting arms needs none, and a log would be read a unit a row.
        spec = unmeasured(spec.replace(sequential=None))
    data, armless = _armed(data, spec)
    own_read = _units.find(spec.design.kind, "read")
    needs = {metric.name: Needs(moments=False) for metric in spec.metrics or ()}
    reading = (own_read or read)(data, spec, {} if own_read else needs)
    arms = reading.arms if armless is None else replace(reading.arms, unassigned=armless)
    rows = [_tested("arm_sizes", arms)]
    if spec.design.kind == "interleaved":  # what it counts are pairs, not users
        rows = [_of_pairs(rows[0])]
    if spec.by is not None and rows[0].finding in ("consistent", "mismatch"):
        rows += _by_segment(data, spec, reading, arms)
    rows += [
        _absent("unassigned_units", arms.unassigned),
        _absent("units_in_two_arms", arms.mixed),
        *_triggered(reading.trigger, arms),
    ]
    return Health(tuple(rows), reading.backend)


def _armed(data: object, spec: Spec) -> tuple[object, int | None]:
    """The table without the units that have no arm, and how many: counted, not refused.

    A unit with an arm in some of its rows keeps them, and `read` refuses the empty ones. None where
    the data is no table, as a source counts its own.
    """
    if spec.arm is None or isinstance(data, Summary) or _units.find(spec.design.kind, "read"):
        return data, None
    if word := source_of(data):
        own = _units.find(word, "armed")
        return own(data, spec) if own else (data, None)
    try:
        frame = behind(data)
    except (TypeError, nw.exceptions.DuplicateError):
        return data, None
    if spec.arm not in frame.columns:
        return data, None
    gone = absent(frame[spec.arm])
    if not gone.any():
        return data, 0
    if spec.unit is None or spec.unit not in frame.columns:
        return frame.filter(~gone).to_native(), int(gone.sum())
    armed = frame.filter(~gone)[spec.unit].unique()
    lost = frame.filter(gone)[spec.unit].unique()
    lost = lost.filter(~lost.is_in(armed))
    return frame.filter(~frame[spec.unit].is_in(lost)).to_native(), len(lost)


def arm_sizes(
    counts: Mapping[object, int],
    allocation: Mapping[Any, float],
    *,
    alpha: float = ALPHA,
    once: bool = False,
) -> Check:
    """Whether counts you have fit the shares planned, each unit (or cluster) drawn on its own.

    The test may be repeated as units arrive: the chance that it ever fails a sound experiment is at
    most `alpha`. `once=True` is Pearson's chi-square test, for a single look whose time was fixed
    beforehand; it finds a smaller mismatch.
    """
    alpha, design = check_alpha(alpha), Randomized(allocation=allocation, scheme="independent")
    if not isinstance(once, bool):
        refuse("invalid_option", field="once", value=once, route="once=True or once=False")
    if len(design.allocation or ()) < 2:
        route = "allocation=<the share of every arm, control included>"
        refuse("invalid_option", field="allocation", value=allocation, route=route)
    found = _counts(counts, design.allocation)
    arms = Arms(found, shares=design.allocation, scheme=design.scheme)
    return _tested("arm_sizes", arms, alpha=alpha, once=once)


def by_day(
    data: object,
    spec: Spec | None = None,
    *,
    count: str | None = None,
    **given: Unpack[Given],
) -> Health:
    """Each arm's units and share by day of enrollment, and the test of the arm sizes up to it.

    `data` has a row per unit, or per unit and day with `unit=`, and `exposed` names the column of
    when a unit entered. A table of counts has a row per day and arm, and `count` names the
    column of that day's new units. An `incr.Exposures` names its own columns: its users are counted
    in the warehouse, all that were assigned, whatever its trigger. Once a day fails, so do those after it. The interval of a share describes one day and tests nothing;
    it misses the share at a rate of `alpha`, 0.05 unless you say another.
    """
    spec = (spec or Spec()).adding(**given)
    tail = spec.alpha / 2.0
    _check_units_drawn(spec)
    logged = source_of(data) == "exposures"
    if logged:
        data, spec, count = _counted_there(data, spec, count)
    frame = _enrolled(data, spec, count)
    line = entry_line(frame[spec.exposed])
    days, day = np.unique(line.number, return_inverse=True)
    arms = split(frame[spec.arm], frame[spec.arm].is_null())
    planned = getattr(spec.design, "allocation", None)
    _check_planned(arms.labels, planned)
    labels = in_order({*arms.labels, *(planned or ())})
    place = np.array([labels.index(arm) for arm in arms.labels], dtype=np.int64)[arms.place]
    weights = None if count is None else _whole(frame[count])
    cells = np.bincount(day * len(labels) + place, weights, len(days) * len(labels))
    new = cells.astype(np.int64).reshape(len(days), len(labels))
    so_far = new.cumsum(axis=0)
    total = so_far.sum(axis=1, keepdims=True)
    # Beta(1 + n, 1 + the others): what a flat start says of an arm's share (§2.2).
    beta = 1.0 + so_far, 1.0 + total - so_far
    lower, upper = special.betaincinv(*beta, tail), special.betainccinv(*beta, tail)
    drawn = Arms({}, shares=planned, scheme=getattr(spec.design, "scheme", None))
    rows, most = [], None
    if planned is not None and len(days):
        shares = check_arms(replace(drawn, units=dict.fromkeys(labels, 1))).expected
        by_arm = new[:, [labels.index(arm) for arm in shares]].T
        most = np.maximum.accumulate(evidence_by_day(by_arm, shares, days)).tolist()
    for at, shown in enumerate(day_labels(line, days)):
        held = dict(zip(labels, so_far[at].tolist(), strict=True))
        tested = check_arms(replace(drawn, units=held))
        if tested.reason is None:  # as in `incr.analyze`, a day that failed is not taken back
            tested = replace(tested, log_e_value=most[at], finding=found_at(most[at]))
        for arm, name in enumerate(labels):
            some = bool(total[at, 0])
            rows.append(
                DayRow(
                    shown,
                    name,
                    int(new[at, arm]),
                    held[name],
                    held[name] / int(total[at, 0]) if some else None,
                    float(lower[at, arm]) if some else None,
                    float(upper[at, arm]) if some else None,
                    1.0 - spec.alpha,
                    tested.expected[name] if tested.expected else None,
                    tested.p_value,
                    tested.finding,
                    tested.reason,
                )
            )
    return Health(tuple(rows), None if logged else str(frame.implementation))


def _tested(
    name: str, arms: Arms, *, alpha: float = ALPHA, once: bool = False, segment: str | None = None
) -> Check:
    """The test of arm sizes as a row, at a level of its own."""
    found = check_arms(arms)
    counted = "clusters" if found.clusters else "units"
    details = {counted: dict(found.counts), "planned": found.expected}
    if found.finding == "unavailable":
        finding = "not_asked" if found.reason in NOTHING_PLANNED else "unavailable"
        return Check(name, finding, None, found.reason, segment, details=details)
    details["log_e_value"] = found.log_e_value
    if found.then:
        details["plainest"] = found.plainest
    reason = "not_dated" if arms.entered == {} else None
    p, failed = found.p_value, found.log_e_value >= -math.log(alpha)
    if once:
        total = sum(found.counts.values())
        planned = {arm: share * total for arm, share in found.expected.items()}
        square = sum((found.counts[arm] - size) ** 2 / size for arm, size in planned.items())
        p = float(special.chdtrc(len(planned) - 1, square))
        failed, reason = p < alpha, "sparse_arms" if min(planned.values()) < SPARSE else None
        details["chi_square"] = square
    finding = "mismatch" if failed else "consistent"
    return Check(name, finding, p, reason, segment, details=details)


def _of_pairs(row: Check) -> Check:
    """The row of a merged list, whose counts are competing pairs placed first."""
    if row.reason == "not_counted":
        return replace(row, reason="no_first_picks", details={})
    details = {"pairs" if name == "units" else name: held for name, held in row.details.items()}
    return replace(row, details=details)


def _by_segment(data: object, spec: Spec, reading: Reading, assigned: Arms) -> list[Check]:
    """The same test in every segment; each gets its part of the chance of a false alarm.

    The counts come from the reading of every source; a table in memory that its design reads
    itself has none, and is counted here.
    """
    segments = reading.segment_arms
    if not segments and source_of(data) is None and not isinstance(data, Summary):
        table = check_table(data, spec, {}, (spec.by,), control=None)
        segments = table.in_segments(table.splits[spec.by])
    if not segments:
        return [
            Check("arm_sizes", "unavailable", reason="not_recorded", segment=label)
            for label in reading.segments
        ]
    rows, level = [], ALPHA / len(segments)
    for segment, held in segments.items():
        counts = dict.fromkeys(assigned.units, 0) | held
        clusters = None if assigned.clusters is None else counts
        arms = replace(assigned, units=counts, clusters=clusters, entered=None)
        rows.append(_tested("arm_sizes", arms, alpha=level, segment=segment))
    return rows


def _absent(name: str, units: int | None) -> Check:
    """Units that should not be there: how many, and a warning when there are any."""
    if units is None:
        return Check(name, "unavailable", reason="not_recorded")
    return Check(name, "warning" if units else "consistent", details={"units": units})


def _triggered(trigger: Trigger | None, assigned: Arms) -> list[Check]:
    """What is known of the units a trigger picked, none of which proves the trigger sound (§4.2)."""
    if trigger is None:
        return [Check("trigger", "not_asked", reason="no_trigger")]
    # Whatever the scheme: among triggered units only their planned shares are compared (§4.1).
    arms = replace(trigger.arms, scheme="independent", unchecked=None)
    rows = [_tested("triggered_arm_sizes", arms)]
    if trigger.arms.unchecked == "not_counted":
        rows.append(Check("trigger_rates", "unavailable", reason="not_counted"))
    else:
        rates = {arm: arms.units.get(arm, 0) / n for arm, n in assigned.units.items() if n}
        silent = 0.0 in rates.values()  # it fires in some arms only: part of the treatment
        finding, reason = ("warning", "silent_arm") if silent else ("described", None)
        rows.append(Check("trigger_rates", finding, reason=reason, details={"rates": rates}))
    for metric, days in sorted(trigger.days.items()):
        last, complete = days or (None, None)
        finding, reason = ("described", None) if complete else ("warning", "not_certified")
        if days is None:
            finding, reason = "unavailable", "not_recorded"
        details = {"last_day": last, "complete_day": complete}
        rows.append(Check("trigger_days", finding, None, reason, metric=metric, details=details))
    for feed, through in trigger.feeds.items() or [(None, None)]:
        finding, reason = ("described", None) if through else ("unavailable", "not_certified")
        details = {"complete_through": through}
        rows.append(Check("trigger_feed", finding, None, reason, feed=feed, details=details))
    return rows


def _counts(counts: object, planned: Mapping[str, float]) -> dict[str, int]:
    """Counts by label, each whole and not negative."""
    if not isinstance(counts, Mapping):
        route = "counts={'<arm>': <its units>}"
        refuse("invalid_option", field="counts", value=counts, route=route)
    found = {}
    for arm, units in counts.items():
        name = label(arm)
        if name is None or name in found:
            route = "counts=<one entry for every arm of the allocation>"
            refuse("invalid_option", field="counts", value=arm, route=route)
        found[name] = _whole_number(units, f"counts[{name!r}]")
    _check_planned(found, planned)
    return found


def _whole_number(value: object, name: str) -> int:
    number = isinstance(value, int | float | np.number) and not isinstance(value, bool)
    if not number or not 0 <= value <= MOST or value != int(value):
        code = "out_of_range" if number else "invalid_option"
        refuse(code, field=name, value=value, route=f"{name}: a whole number from 0 to 2**53")
    return int(value)


def _check_planned(arms: object, planned: Mapping[str, float] | None) -> None:
    for arm in arms if planned is not None else ():
        if arm not in planned:
            route = f"allocation={{..., {arm!r}: <its share>}} or the counts without that arm"
            route += spelling_route(arm, planned)
            allowed = tuple(planned)
            refuse("undeclared_arm", field="allocation", value=arm, allowed=allowed, route=route)


def _check_units_drawn(spec: Spec) -> None:
    if getattr(spec.design, "cluster", None) is not None:
        route = "data=<a table with a row per cluster>, with the design without cluster="
        reason = "whole clusters were drawn, and they enter over many days"
        value = spec.design.cluster
        refuse("unsupported", field="cluster", value=value, route=route, reason=reason)


def _counted_there(data: Any, spec: Spec, count: str | None) -> tuple[object, Spec, str]:
    """The units of an `incr.Exposures` by day of exposure and arm, as a table of counts, the spec
    that reads it, and its column of counts.
    """
    if count is not None:
        route = "without count=, or a table of counts as data="
        reason = "the exposures are a log, whose users are counted"
        refuse("conflicting_option", field="count", value=count, route=route, reason=reason)
    named = {name: getattr(spec, name) for name in ("arm", "unit", "exposed", "date")}
    named = {name: one for name, one in named.items() if one is not None}
    asked = unmeasured(Spec(control="(any)", **named))  # nothing is compared with it
    entered = summary_of(replace(data, trigger=None), asked).arms.entered
    table = {
        "exposed": [date.fromordinal(EPOCH + int(day)) for day, _ in entered],
        "arm": [arm for _, arm in entered],
        "units": [*entered.values()],
    }
    spec = spec.replace(arm="arm", exposed="exposed", unit=None)
    return nw.from_dict(table, backend="pyarrow").to_native(), spec, "units"


def _enrolled(data: object, spec: Spec, count: str | None) -> nw.DataFrame:
    """The arm and first exposure of every unit once, or the counts of every day and arm."""
    frame = open_table(data)
    named = {"arm": spec.arm, "exposed": spec.exposed}
    named |= {"unit": spec.unit} if count is None and spec.unit else {}
    named |= {"count": count} if count is not None else {}
    for role, column in named.items():
        if column is None:
            refuse("missing_option", field=role, value=None, route=f"{role}='<column>'")
        if column not in frame.columns:
            allowed, route = tuple(frame.columns), f"{role}=<one of the table's columns>"
            refuse("unknown_column", field=role, value=column, allowed=allowed, route=route)
        if gone := int(missing(frame[column]).sum()):
            route = f"data=<the table without the rows whose {column!r} is null>"
            details = {"rows": gone}
            refuse("missing_values", field=role, value=column, route=route, details=details)
    if "unit" not in named:
        return frame
    found = frame.select(*dict.fromkeys(named.values())).unique()
    if found[spec.unit].n_unique() < len(found):
        route = f"data=<the table with one arm and one {spec.exposed!r} in every row of a unit>"
        refuse("varying_unit", field="unit", value=spec.unit, route=route)
    return found


def _whole(column: nw.Series) -> np.ndarray:
    """A column of counts as floats, exact below 2**53."""
    for value in column.unique().to_list():
        _whole_number(value, f"count={column.name!r}")
    return column.to_numpy().astype(np.float64)
