"""Is the data behind an experiment in order: the arms' sizes, day by day too, and a trigger's.

The test that holds however often it is looked at is `sample_ratio.py`'s; here are the places it is
asked from besides an analysis. Section numbers are those of pilot/features/srm_health/method.md.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Unpack

import narwhals as nw
import numpy as np
from scipy import special

from incr import _units
from incr.cells import Arms, Day, Needs, Trigger
from incr.columns import missing, open_table
from incr.days import day_labels, read_line
from incr.design import Randomized, in_order, label
from incr.errors import check_alpha, refuse
from incr.reading import read
from incr.sample_ratio import ALPHA, check_arms
from incr.sample_ratio import REASONS as UNTESTED
from incr.segments import split
from incr.spec import Given, Spec, unmeasured
from incr.tables import aligned, as_frame, as_text

MOST = 2**53  # units a count may hold: beyond it a float skips whole numbers
SPARSE = 5  # planned units in an arm below which the test of a single look is only rough
REASONS = UNTESTED | {  # the words of `Check.reason`
    "sparse_arms": f"an arm was planned fewer than {SPARSE} units, so the p-value is only rough",
    "not_recorded": "the source cannot tell, such as a table without unit=",
    "no_trigger": "no trigger was declared",
    "silent_arm": "the trigger fires in some arms only, so it is part of the treatment",
    "not_certified": "the source does not say through when its events are complete",
}
NOTHING_PLANNED = ("observational", "fixed_by_design")  # no question, rather than no answer


@dataclass(frozen=True, slots=True)
class Check:
    """One question about the data, and its answer."""

    check: str  # what was asked, such as "arm_sizes"
    finding: str
    # "consistent" or "mismatch" when it was tested; "described": nothing was tested, this is what
    # was seen; "warning": something is there that should not be; "unavailable": the question
    # stands and cannot be answered; "not_asked": nothing declared raises it
    p_value: float | None = None
    reason: str | None = None  # why it is "unavailable", "not_asked" or a "warning"
    segment: str | None = None
    metric: str | None = None
    feed: str | None = None  # the source of events it is about
    details: Mapping[str, object] = field(default_factory=dict)  # the numbers behind it


@dataclass(frozen=True, slots=True)
class DayRow:
    """One arm on one day of enrollment; a day's test is on every unit up to it."""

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
class Health:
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

    def __repr__(self) -> str:
        said = dict.fromkeys(row.reason for row in self.rows if row.reason)
        remarks = [f"{reason}: {REASONS[reason]}" for reason in said]
        counts = [_counted(row) for row in self.rows if isinstance(row, Check)]
        return "\n".join(
            [*aligned(as_text(self.rows, self._names())), *filter(None, counts), *remarks]
        )


def _counted(row: Check) -> str | None:
    """The numbers behind a "mismatch" or a "warning", as one line."""
    held, about = row.details, " ".join(filter(None, (row.check, row.segment)))
    if row.finding not in ("mismatch", "warning"):
        return None
    if "rates" in held:
        rates = (f"{arm} {rate:.3g}" for arm, rate in held["rates"].items())
        return f"{about}: the trigger fired for this share of {', '.join(rates)}"
    if "planned" in held:
        grain = "clusters" if "clusters" in held else "units"
        counts = ", ".join(f"{arm} {held[grain].get(arm, 0):,}" for arm in held["planned"])
        planned = ", ".join(f"{100.0 * share:.4g}%" for share in held["planned"].values())
        return f"{about}: {counts} {grain}; planned {planned}"
    return f"{about}: {held['units']:,}" if "units" in held else None


def check(data: object, spec: Spec | None = None, **given: Unpack[Given]) -> Health:
    """Whether the data behind an analysis is in order, before its outcomes are read.

    It takes what `incr.analyze` takes and leaves the metrics unread, so missing outcomes do not
    matter. Only with a trigger are they read, for the last day of their events; leave out
    `metrics=` if they are not in order yet. With `by=` every segment's arms are tested too,
    together at the same chance of a false alarm as one test.
    """
    spec = (spec or Spec()).adding(**given)
    if spec.metrics is None or getattr(data, "trigger", None) is None:
        spec = unmeasured(spec)
    own_read = _units.find(spec.design.kind, "read")
    needs = {metric.name: Needs(moments=False) for metric in spec.metrics or ()}
    reading = (own_read or read)(data, spec, {} if own_read else needs)
    rows = [_tested("arm_sizes", reading.arms)]
    if spec.by is not None and rows[0].finding in ("consistent", "mismatch"):
        rows += _by_segment(data, spec, reading.arms)
    rows += [
        _absent("unassigned_units", reading.arms.unassigned),
        _absent("units_in_two_arms", reading.arms.mixed),
        *_triggered(reading.trigger, reading.arms),
    ]
    return Health(tuple(rows), reading.backend)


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
    return _tested("arm_sizes", _drawn(found, design.allocation), alpha=alpha, once=once)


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
    column of that day's new units. The interval of a share describes one day and tests nothing;
    it misses the share at a rate of `alpha`, 0.05 unless you say another.
    """
    spec = (spec or Spec()).adding(**given)
    tail = spec.alpha / 2.0
    frame = _enrolled(data, spec, count)
    line = read_line(frame[spec.exposed], "exposed")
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
    rows = []
    for at, date in enumerate(day_labels(line, days)):
        held = dict(zip(labels, so_far[at].tolist(), strict=True))
        tested = check_arms(replace(drawn, units=held))
        for arm, name in enumerate(labels):
            some = bool(total[at, 0])
            rows.append(
                DayRow(
                    date,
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
    return Health(tuple(rows), str(frame.implementation))


def _drawn(units: Mapping[str, int], shares: Mapping[str, float]) -> Arms:
    return Arms(units, shares=shares, scheme="independent")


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
    p, reason, failed = found.p_value, None, found.log_e_value >= -math.log(alpha)
    if once:
        total = sum(found.counts.values())
        planned = {arm: share * total for arm, share in found.expected.items()}
        square = sum((found.counts[arm] - size) ** 2 / size for arm, size in planned.items())
        p = float(special.chdtrc(len(planned) - 1, square))
        failed, reason = p < alpha, "sparse_arms" if min(planned.values()) < SPARSE else None
        details["chi_square"] = square
    finding = "mismatch" if failed else "consistent"
    return Check(name, finding, p, reason, segment, details=details)


def _by_segment(data: object, spec: Spec, assigned: Arms) -> list[Check]:
    """The same test in every segment; each gets its part of the chance of a false alarm."""
    frame = open_table(data)
    if spec.date is not None:  # what a unit's rows say of it was checked to agree
        frame = frame.select(spec.unit, spec.arm, spec.by).unique()
    arms = split(frame[spec.arm], frame[spec.arm].is_null())
    column = frame[spec.by]
    column = column.fill_nan(None) if column.dtype.is_float() else column
    segments = split(column, column.is_null())
    cells = segments.place * len(arms.labels) + arms.place
    sizes = np.bincount(cells, minlength=len(segments.labels) * len(arms.labels))
    rows = []
    for segment, held in zip(segments.labels, sizes.reshape(-1, len(arms.labels)), strict=True):
        units = dict.fromkeys(assigned.units, 0) | dict(
            zip(arms.labels, held.tolist(), strict=True)
        )
        level = ALPHA / len(segments.labels)
        drawn = _drawn(units, assigned.shares)
        rows.append(_tested("arm_sizes", drawn, alpha=level, segment=segment))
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
            allowed = tuple(planned)
            refuse("undeclared_arm", field="allocation", value=arm, allowed=allowed, route=route)


def _enrolled(data: object, spec: Spec, count: str | None) -> nw.DataFrame:
    """The arm and first exposure of every unit once, or the counts of every day and arm."""
    if getattr(spec.design, "cluster", None) is not None:
        route = "data=<a table with a row per cluster>, with the design without cluster="
        reason = "whole clusters were drawn, and they enter over many days"
        value = spec.design.cluster
        refuse("unsupported", field="cluster", value=value, route=route, reason=reason)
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
