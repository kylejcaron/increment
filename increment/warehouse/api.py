"""What the core calls for data in a warehouse: an `Exposures`, or an Ibis table with a row per unit.

Sums are taken in the warehouse. A metric whose unit needs a value of every unit is read by fetching
one row per unit, which `incr.reading` then reads as it reads any table.
"""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from functools import partial, reduce
from operator import and_
from types import MappingProxyType

import ibis
import narwhals as nw
import numpy as np
import pyarrow as pa

from increment.cells import TAKEN, UPTAKE, Arms, Needs, Note, Reading, Slice, Trigger
from increment.columns import RESERVED
from increment.days import LATER, MOST_DAYS, entry_days, not_over
from increment.design import in_order, label
from increment.errors import SHOWN, hidden, refuse
from increment.metrics import Metric, made_by, written
from increment.pilot import MOST_WEEKS, Entries, week_edges
from increment.reading import read as read_table
from increment.reading import read_summary, split_arms, told_once, triggered
from increment.segments import split_by
from increment.spec import Spec
from increment.stored import EXPOSED_DAY, TAKEN_DAY, check_table, connection, name_of, union
from increment.summary import PER_UNIT, Summary, refuse_summed, single_precision, uptake_of
from increment.table_checks import (
    check_copied,
    check_uptake_days,
    gap_routes,
    one_row_each,
    refuse_copy,
    refuse_itself,
    refuse_split,
    refuse_uptake,
    value_routes,
)
from increment.traffic import WEEK
from increment.warehouse.exposures import DAY, LATEST, Exposures
from increment.warehouse.measure import UNDEFINED, Measure, earlier, same
from increment.warehouse.statement import Statement, check_column, check_spelling, local_day, word
from increment.warehouse.sums import SumRequest, Sums, account, number, requests, segment_of
from increment.warehouse.units import (
    UnitSteps,
    is_outcome,
    refuse_conflicting,
    refuse_gaps,
    refuse_relabelled,
    without_nan,
)

MOST_COUNTED = 1_000_000  # rows of units by day and arm: with more, the days are none
# The first and last days of entry events; a time at or past them is taken to be on no day.
NO_DAY_BEFORE, NO_DAY_AFTER = date(1000, 1, 1), date(9999, 1, 1)


def schema(data: object) -> dict[str, str]:
    """What each column holds that a metric may name, as words of `cells.Schema`."""
    if isinstance(data, Exposures):
        kinds = {name: data.table[name].type() for name in data.table.columns}
        found = {name: word(kind) for name, kind in kinds.items()} | {DAY: "time"}
        for name, one in data.measures.items():
            trait = one.kind == "latest"
            found[name] = word(one.events.table[one.column].type()) if trait else "number"
    else:
        found = {name: word(kind) for name, kind in data.schema().items()}
    return {name: held for name, held in found.items() if held}


def read(data: object, spec: Spec, needs: Mapping[str, Needs]) -> Reading:
    """The data of one analysis."""
    source = _source(data, spec, needs, split_by(None, spec), (spec.trend,) if spec.trend else ())
    if source.fetched:
        return source.reading()
    return read_summary(source.summary(), source.spec, needs, units=True)


def summary(data: object, spec: Spec, by: object, needs: Mapping[str, Needs]) -> Summary:
    """The sums for the analysis without `by` and by each of its columns, and for a trend."""
    return _summed(data, spec, by, needs, control=False).summary()


def pilot(
    data: object, spec: Spec
) -> tuple[Summary, dict[str, dict[tuple[int, int, int], float]], dict[str, int]]:
    """The sums of one metric, and by arm those of the products of three of its columns, for how
    skewed it is; without the latter by cluster or segment, and for a conversion. Of clusters, by arm
    how many still wait: they have units that count, and none whose window is over.
    """
    source = _summed(data, spec, None, {})
    (metric,) = source.metrics
    alone = source.cluster is None and not source.by
    source.cubed = alone and metric.kind != "conversion"
    source.piloted = True
    summary = source.summary()
    waiting = {}
    if source.cluster is not None:
        over = source.by_arm("clusters_over")
        waiting = {arm: n - over[arm] for arm, n in source.by_arm("clusters_used").items()}
    return summary, source.cubes, waiting


def entries(data: object, spec: Spec, control: str) -> Entries | None:
    """The weeks of one metric of a log, in one statement. None for a metric that is no measure of
    what happened, or one that leaves out units without a value.
    """
    (metric,) = spec.metrics
    measures = [data.measures.get(name) for name in metric.measured]
    if any(one is None or not is_outcome(one) or one.missing == "skip" for one in measures):
        return None
    source = _source(data, spec, {}, (), ())
    days = MOST_WEEKS * WEEK
    if data.observed_through != LATEST:
        days = (data.observed_through - data.start).days + 1
    offsets = week_edges(max(days, WEEK))
    # A trigger can fire after a week's end, so its units are read week by week too.
    ends = data.trigger is None and all(one.after is not None for one in measures)
    limits = [*measures, *filter(None, [data.trigger])]  # the tables a week must be complete in
    step, units = source.query.step, source.units
    # Weeks count from the first unit's day of entry, as in memory, not from `start`.
    first = step("first_entry", units.aggregate(first=units.exposed_day.min()))
    stacked = _stacked(source, metric, limits, first, offsets, ends=ends)
    cubed = metric.kind != "conversion"
    sums = Sums(
        source.query,
        source.asked,
        splits=("week", "until", "entered"),
        clustered=False,
        uptake=None,
        units=stacked,
        cubed=cubed,
        centred=("entered",),
    )
    over = reduce(and_, [stacked[f"in_{name}"] for name in metric.measured], stacked.counted)
    counts = stacked.group_by("arm", "value_week", "value_until", "value_entered").aggregate(
        assigned=stacked.count(),
        picked=stacked.count(where=stacked.counted),
        over=stacked.count(where=over),
    )
    facts = units.aggregate(first=units.exposed_day.min(), latest=units.exposed_day.max())
    facts = facts.cross_join(source.found.loaded)
    parts = [
        _spread(source.query, sums.of(stacked, "weeks"), "weeks"),
        _spread(source.query, step("week_counts", counts), "counts"),
        step("week_facts", facts.mutate(part=ibis.literal("facts"))),
    ]
    step("result", union(parts))
    rows = source.query.run().to_pylist()
    found = {name: [row for row in rows if row["part"] == name] for name in ("weeks", "counts")}
    (facts,) = (row for row in rows if row["part"] == "facts")
    edges = [source.found.edge(one, facts) for one in limits]  # of every table of its chain
    if None in edges:
        return None
    day_one, held = facts["first"], {}
    # A week past the last day a table is complete would count what is to come as nothing.
    whole = min(len(offsets), len(week_edges((min(edges) - day_one).days + 1)))
    for row in found["weeks"]:
        for key, moments in sums.moments([row], None).items():
            cubes = sums.cubes([row])[key.arm] if cubed else {}
            held[key.arm, row["value_week"], row["value_entered"]] = moments, cubes
    weeks = 0 if ends else len(offsets)
    by_week = [{} for _ in range(weeks + 1)]
    for row in sorted(found["counts"], key=lambda row: (row["value_week"], row["value_entered"])):
        week, day, arm = row["value_week"], row["value_entered"], label(row["arm"])
        counts = row["assigned"], row["picked"], row["over"]
        by_week[week].setdefault(arm, {})[day] = *held.get((arm, week, day), (None, {})), counts
    entered = (facts["latest"] - day_one).days + 1
    return Entries(day_one, entered, control, by_week * whole if ends else by_week[1 : whole + 1])


def _stacked(
    source: "_Exposed",
    metric: Metric,
    limits: Sequence,
    first: object,
    offsets: Sequence[int],
    *,
    ends: bool,
) -> object:
    """One row for a unit without events, which holds the same values through all its weeks, and one
    for each week of any other: each with its day of entry, 1 being the first unit's, the first
    week it stands for and the last, `until`.
    """
    units, last = source.units.cross_join(first), len(offsets)
    since = [source.found.edge(one, units) for one in limits]
    units = units.mutate(
        value_entered=units.exposed_day.delta(units.first, unit="day") + 1,
        begun=units.start_day.delta(units.first, unit="day"),
        complete=ibis.least(*(edge.delta(units.first, unit="day") for edge in since)),
    )
    if not ends:
        units = source.found.through(units, metric.measured, offsets)
    columns = [f"{word}_{name}" for name in metric.columns for word in ("value", "in")]
    if ends:
        rows = units.filter(units.value_entered <= last * WEEK)
        week = ibis.literal(0, "int64")
        chosen = ["arm", "counted", "value_entered", *columns]
        return rows.select(*chosen, value_week=week, value_until=week)
    # A unit is in the weeks from the one it entered in to the last every table is complete for.
    units = units.mutate(
        value_week=(units.value_entered + 6) // 7,
        value_until=ibis.least((units.complete + 1) // 7, last),
    )
    state = [f"{word}_{name}" for name in metric.measured for word in ("value", "in")]
    kept = ["arm", "value_entered", *(name for name in columns if name not in state)]

    def on(table: object, week: object, held: int) -> dict:
        """A unit's values and flags at the end of `week`, of its rows through week `held`."""
        return source.found.state(table, metric.measured, 7 * week - 1 - table.begun, held)

    # A unit without events holds one value throughout, and flags that turn once at most.
    opens, closes = (on(units, units[w], 1) for w in ("value_week", "value_until"))
    same = [opens[name].identical_to(closes[name]) for name in closes]
    plain = reduce(and_, same, ~units.events & (units.value_week <= units.value_until))
    units = source.query.step("split", units.mutate(plain=plain))
    # One row for such a unit, and a row for each week of any other; none past the last week. One
    # pass of `units`: BigQuery writes a step out again wherever it is named.
    top = ibis.ifelse(units.plain, units.value_week, units.value_until) + 1
    rows = units.mutate(week=ibis.range(units.value_week, top).unnest())
    rows = source.query.step("by_week", rows)
    at = ibis.ifelse(rows.plain, rows.value_until, rows.week)
    held = ibis.ifelse(rows.plain, 1, rows.week)  # whose columns of `through` the row reads
    weekly = [on(rows, at, w) for w in range(1, last + 1)]
    state = {
        name: ibis.cases(*((held == w, found[name]) for w, found in enumerate(weekly, 1)))
        for name in weekly[0]
        if name != "counted"
    }
    rows = rows.select(
        *kept,
        value_week=ibis.ifelse(rows.plain, rows.value_week, rows.week),
        value_until=at,
        counted=weekly[0]["counted"],
        **state,
    )
    return source.query.step("stacked", rows)


def _spread(query: Statement, rows: object, part: str) -> object:
    """The sums of runs of weeks, each added into every week it holds: runs of one day of entry
    share a centre, so their sums add up.
    """
    keys = ["arm", "value_week", "value_entered"]
    # Windows that end are read as one week, 0.
    week = ibis.range(rows.value_week, rows.value_until + 1).unnest()
    held = query.step(f"{part}_each", rows.mutate(value_week=week))
    adds = {}
    for name in held.columns:
        one = held[name]
        if name in (*keys, "value_until", "part"):
            continue
        if re.fullmatch(r"(p|most)\d+_\d+", name):  # the same in every run
            adds[name] = one.max()
        elif re.fullmatch(r"on\d+", name):
            adds[name] = one.any()
        else:
            adds[name] = query.total(one) if one.type().is_floating() else one.sum()
    found = held.group_by(keys).aggregate(**adds)
    return query.step(f"{part}_spread", found.mutate(part=ibis.literal(part)))


def traffic(data: object, unit: str, date: str) -> pa.Table:
    """The units first seen on each day of a table of entry events, and its last day, with 0."""
    if isinstance(data, Exposures):
        end = data.end or "its last day"
        rows = f"<the rows of its table from {data.start} to {end}>"
        route = f"incr.Traffic.from_data({rows}, unit={data.unit!r}, date={data.exposed!r})"
        reason = "its start, end and trigger choose units, and traffic is every unit that came"
        refuse("unsupported", field="data", value=repr(data), route=route, reason=reason)
    check_column("unit", unit, data)
    check_column("date", date, data, "time")
    query = Statement(connection([data]))
    # In UTC, as `_LazyTable.entry_day` takes it: a session has a clock of its own.
    day = local_day(query.instant(data[date]), timedelta(0))
    # An infinite time is on no day and no library holds it: the ends of the calendar stand for it.
    day = ibis.ifelse(day > ibis.literal(NO_DAY_AFTER), ibis.literal(NO_DAY_AFTER), day)
    day = ibis.ifelse(day < ibis.literal(NO_DAY_BEFORE), ibis.literal(NO_DAY_BEFORE), day)
    rows = data.select(unit=without_nan(data[unit]), day=day)
    rows = query.step("entries", rows.filter(rows.unit.notnull(), rows.day.notnull()))
    firsts = query.step("first_days", rows.group_by("unit").aggregate(day=rows.day.min()))
    counts = firsts.group_by("day").aggregate(new=firsts.count())
    last = rows.aggregate(day=rows.day.max(), new=ibis.literal(0, "int64"))
    query.step("traffic", counts.union(last.filter(last.day.notnull())))
    found = query.run()
    if {NO_DAY_BEFORE, NO_DAY_AFTER} & set(found["day"].to_pylist()):
        route = f"data=<the table without the rows whose {date!r} is infinite or beyond any year>"
        reason = "a time in it is on no day of the calendar"
        refuse("invalid_option", field="date", value=date, route=route, reason=reason)
    return found


def _summed(
    data: object, spec: Spec, by: object, needs: Mapping[str, Needs], *, control: bool = True
) -> "_LazyTable | _Exposed":
    """The source of a summary, refused if it needs a value of every unit."""
    trends = (spec.trend,) if spec.trend else ()
    source = _source(data, spec, needs, split_by(by, spec), trends, control=control)
    if source.fetched:
        if spec.sequential is not None:
            refuse("unsupported", field="sequential", value=spec.sequential.method, **PER_UNIT)
        for metric in source.metrics:
            if needs.get(metric.name, Needs()).values:
                refuse_summed(metric)
        reason = "a unit's days are put together from its rows in memory, not in the warehouse"
        route = "data=<the table>.to_polars(), or incr.Exposures(<its units>, ..., measures=...)"
        refuse("unsupported", field="date", value=spec.date, route=route, reason=reason)
    source.kept = True
    return source


def units(data: object, spec: Spec) -> tuple[pa.Table, Spec]:
    """A row per unit in memory with the columns a spec names, checked as an analysis checks them,
    and the spec that reads those rows as one of a dataframe.
    """
    needs = {metric.name: Needs(values=True) for metric in spec.metrics or ()}
    source = _source(data, spec, needs, split_by(None, spec), ())
    source.fetched = True  # without a metric too
    return source.rows()


def armed(data: object, spec: Spec) -> tuple[object, int | None]:
    """A table without the units that have no arm in any row, and how many those are. An
    `Exposures` counts its own.
    """
    if isinstance(data, Exposures) or spec.arm not in data.columns:
        return data, None
    held = without_nan(data[spec.arm]).notnull()
    if spec.unit is None or spec.unit not in data.columns:
        units = data.select(held=held)
    else:
        units = data.group_by(spec.unit).aggregate(held=held.any())
        # Not `any`, which Ibis takes over the rows so far in Snowflake and in BigQuery.
        held = without_nan(data[spec.arm]).count().over(group_by=spec.unit) > 0
    lost = units.aggregate(lost=units.count(where=~units.held))
    lost = Statement(connection([data])).look(lost)["lost"]
    return (data.filter(held) if lost else data), lost


def _source(
    data: object,
    spec: Spec,
    needs: Mapping[str, Needs],
    by: Sequence[str],
    trends: Sequence[str],
    *,
    control: bool = True,
) -> "_LazyTable | _Exposed":
    kind = _Exposed if isinstance(data, Exposures) else _LazyTable
    return kind(data, spec, needs, by, trends, control=control)


def _window_end(one: SumRequest, *, measures: Mapping[str, Measure]) -> int:
    """The day a metric's windows end after exposure. For a look, where only a measure of the days
    before exposure has no end.
    """
    return max((measures[name].after or 0 for name in one.own if name in measures), default=0)


def _spelled(first: int, after: int | None) -> str:
    """A window of a measure as the keyword that makes it."""
    if first == 0 and after is None:
        return "every day"
    if first == 0:
        return f"days={after}"
    return f"band={first}" if after is None else f"band=({first}, {after})"


class _UnitStatement:
    """A statement over a row per unit, and what is made of its answer."""

    query: Statement
    units: object  # the step with a row per unit, its columns those of `UnitSteps.table`
    facts: object  # one row about the whole
    columns: dict[str, str]  # role -> column, as `Summary.columns`
    piloted = False  # whether it is for the size of an experiment, which asks how clusters stand
    cubed = False  # whether products of three columns are summed too, and by arm what they came to
    cubes: Mapping[str, dict[tuple[int, int, int], float]] = MappingProxyType({})
    steps: Sequence[str] = ()  # those no metric names, whose gaps and events are still summed
    kept = False  # whether the sums are for `incr.summarize`, which keeps nothing else

    def __init__(
        self,
        data: object,
        spec: Spec,
        needs: Mapping[str, Needs],
        by: Sequence[str],
        trends: Sequence[str],
        *,
        control: bool = True,
    ) -> None:
        self.compared = control  # whether arms are compared, which asks for a control
        self.data, self.spec, self.needs = data, spec, needs
        self.by, self.trends = by, trends
        self.metrics = spec.metrics or ()
        self.uptake = getattr(spec.design, "uptake", None)
        self.cluster = getattr(spec.design, "cluster", None)
        self.fetched = spec.sequential is not None or any(one.values for one in needs.values())
        self.asked = requests(self.metrics, needs, self.uptake, clustered=self.cluster is not None)

    def named(self) -> tuple[str, ...]:
        """Every column that the analysis names beside unit, arm, cluster and exposure."""
        found = [name for metric in self.metrics for name in metric.columns]
        found += [name for need in self.needs.values() for name in need.columns]
        found += [*self.by, *filter(None, [self.uptake])]
        return tuple(name for name in dict.fromkeys(found) if name not in (UPTAKE, TAKEN))

    def check_types(self, table: object, names: Collection[str]) -> None:
        """Refuse columns of the user's table that hold no numbers where the statement adds them."""
        if self.uptake in names and not table[self.uptake].type().is_boolean():
            check_column("uptake", self.uptake, table, "number")
        added = {name for one in self.asked if one.metric for name in one.names}
        for name in self._summed_names() if not self.fetched else ():
            kind = table[name].type() if name in added and name in names else None
            if kind is None or kind.is_numeric() or kind.is_boolean():
                continue
            own = [metric for metric in self.metrics if name in metric.covariates]
            if own and word(kind) == "category":
                refuse_summed(own[0])
            check_column("metrics", name, table, "number")

    def _of_uptake(self) -> dict[str, object]:
        """How many units have no 0 or 1 in the column of who took up."""
        took = number(self.units, self.uptake)
        empty = took.isnull() | took.isnan()
        return {
            "empty_uptake": self.units.count(where=empty),
            "odd_uptake": self.units.count(where=~empty & took.notin([0.0, 1.0])),
        }

    def ask(self) -> None:
        """Add the last steps and send the statement."""
        units, clustered = self.units, self.cluster is not None
        found = account(
            units,
            self.asked,
            clustered=clustered,
            by_day=bool(self.trends),
            steps=self.steps,
        )
        if self.piloted and clustered:
            (metric,) = self.metrics
            over = reduce(and_, [units[f"in_{name}"] for name in metric.measured], units.counted)
            found["clusters_over"] = units["cluster"].nunique(where=over)
        arms = units.group_by("arm").aggregate(**found)
        step = self.query.step
        parts = [
            step("facts", self.facts.mutate(part=ibis.literal("facts"))),
            step("arms", arms.mutate(part=ibis.literal("arms"))),
        ]
        if self.fetched:
            wanted = [name for name in units.columns if name.startswith("value_")]
            wanted += [] if self.cluster is None else ["cluster"]
            # A look never reads a value that can still change.
            ready = units.counted if self.spec.sequential is None else units.settled
            wanted += ["exposed_day", "taken_day"] if self.uptake is not None else []
            rows = units.filter(ready).select("unit", "arm", "exposed", *wanted)
            parts.append(step("rows", rows.mutate(part=ibis.literal("units"))))
        else:
            self.sums = Sums(
                self.query,
                self.asked,
                splits=self.by,
                clustered=clustered,
                uptake=self.uptake,
                units=units,
                cubed=self.cubed,
            )
            if not clustered:
                parts.append(self.sums.of(units, "whole"))
            elif any(not one.clusters for one in self.asked):
                # Of clusters, the requests that keep no cluster rows are summed over clusters: for
                # the whole, and for each split, which holds one column.
                parts.append(self.sums.of(units, "whole", []))
                parts += [
                    self.sums.of(units, f"cut_{at}", [name]) for at, name in enumerate(self.by, 1)
                ]
            parts += self.sums.clusters(units)
            parts += [self.sums.of(self.by_day(trend), trend) for trend in self.trends]
        day = None if clustered else self.entry_day()
        self.dated = day is not None
        if self.dated:
            days = units.group_by("arm", entered=day).aggregate(assigned=units.count())
            days = days.limit(MOST_COUNTED)  # a text may be another for every unit
            parts.append(step("entered", days.mutate(part=ibis.literal("entered"))))
        for at, name in enumerate(self.by):
            split = units.mutate(segment=without_nan(units[f"value_{name}"]))
            size = split.count() if self.cluster is None else split["cluster"].nunique()
            split = split.group_by("arm", "segment").aggregate(assigned=size)
            split = split.rename({f"value_{name}": "segment"})
            parts.append(step(f"split_{at}", split.mutate(part=ibis.literal(f"split_{at}"))))
        step("result", union(parts))

    def by_day(self, trend: str) -> object:
        raise NotImplementedError

    def entry_day(self) -> object | None:
        """The day each unit entered, or a text or number that `entry_days` reads as one, for counting
        the arms by day; None: no column says it.
        """
        raise NotImplementedError

    def rows(self) -> tuple[pa.Table, Spec]:
        """What `units` gives."""
        raise NotImplementedError

    def answer(self) -> dict[str, pa.Table]:
        """The answer by part, checked."""
        found = self.query.run()
        part = found["part"]
        splits = [f"split_{at}" for at in range(len(self.by))]
        clusters = [f"clusters_{at}" for at in range(len(self.by) + 1)]
        cuts = [f"cut_{at}" for at in range(1, len(self.by) + 1)]
        names = (
            "facts",
            "arms",
            "entered",
            "units",
            "whole",
            *cuts,
            *clusters,
            *splits,
            *self.trends,
        )
        parts = {name: found.filter(pa.compute.equal(part, name)) for name in names}
        self.fact = parts["facts"].to_pylist()[0]
        self.arm_rows = parts["arms"].to_pylist()
        self.entered = _entered(parts["entered"]) if self.dated else None
        self.segment_arms = {
            (name, segment_of(row[f"value_{name}"]), label(row["arm"])): row["assigned"]
            for at, name in enumerate(self.by)
            for row in parts[f"split_{at}"].to_pylist()
        }
        self.check()
        self.check_gaps()
        return parts

    def check(self) -> None:
        raise NotImplementedError

    def total(self, name: str) -> int:
        """A count of `account` over all arms."""
        return sum(int(row.get(name) or 0) for row in self.arm_rows)

    def by_arm(self, name: str) -> dict[str, int]:
        found = {
            label(row["arm"]): int(row[name] or 0)
            for row in self.arm_rows
            if row["arm"] is not None
        }
        return {arm: found[arm] for arm in in_order(found)}  # a warehouse has none of its own

    def check_arms(self) -> None:
        """Refuse arms whose labels read the same, or as one of ours."""
        seen: set[str] = set()
        for row in self.arm_rows:
            text = label(row["arm"])
            if text in (None, *RESERVED) or text in seen:
                reason = "it is reserved" if text in RESERVED else "two labels read so"
                route = f"other labels in {self.columns['arm']!r}"
                value = text if len(self.arm_rows) <= SHOWN else hidden(text)
                refuse("ambiguous_labels", field="arm", value=value, route=route, reason=reason)
            seen.add(text)

    def check_infinite(self, fill: str) -> None:
        for name in self._summed_names():
            if rows := self.total(f"past_{name}"):
                route, reason = fill.format(name), "it holds infinite values or NaN"
                details = {"rows": rows}
                refuse(
                    "missing_values",
                    field="metrics",
                    value=name,
                    route=route,
                    reason=reason,
                    details=details,
                )

    def _summed_names(self) -> list[str]:
        return list(
            dict.fromkeys(n for one in self.asked if one.metric for n in one.metric.columns)
        )

    def check_binary(self) -> None:
        for metric in self.metrics:
            wrong = self.total(f"odd_{metric.outcome}") if metric.kind == "conversion" else 0
            if wrong:
                route = f"metrics=[incr.mean({metric.outcome!r})]"
                refuse(
                    "not_binary",
                    field="metrics",
                    value=metric.outcome,
                    route=route,
                    details={"rows": wrong},
                )

    def check_clusters(self) -> None:
        """Refuse a unit without a cluster, and a cluster with units in two arms."""
        if self.cluster is None:
            return
        if rows := self.total("no_cluster"):
            route = f"a cluster for every unit in {self.cluster!r}"
            refuse(
                "missing_values",
                field="cluster",
                value=self.cluster,
                route=route,
                details={"units": rows},
            )
        if self.fact["split"] and self.spec.design.kind != "observational":
            arm = f"arms=ibis._[{self.columns['arm']!r}].nunique()"
            find = (
                f"<the table>.group_by({self.cluster!r}).aggregate({arm}).filter(ibis._.arms > 1)"
            )
            refuse_split(self.cluster, self.fact["split"], find)

    def check_gaps(self) -> None:
        """Refuse a covariate without a value or a rule for it, for a unit that a metric counts."""
        for m, one in enumerate(self.asked):
            for name in one.metric.covariates if one.metric and not self.fetched else ():
                if rows := self.total(f"without{m}_{name}"):
                    category = self.units[f"value_{name}"].type().is_string()
                    route = gap_routes(
                        one.metric,
                        self.spec,
                        category=category,
                        summed=self.kept and not self.piloted,
                    )
                    made = getattr(self.data, "measures", {}).get(name)
                    if (
                        made is not None
                        and made.no_rows == "missing"
                        and made.kind not in UNDEFINED
                    ):
                        route += f" or no_rows='zero' on the measure {name!r}"
                    refuse(
                        "missing_values",
                        field="covariate",
                        value=name,
                        route=route,
                        details={"rows": rows},
                    )

    def summary(self) -> Summary:
        """The sums of the statement, as the core keeps them."""
        self.ask()
        parts = self.answer()
        whole = parts["whole"].to_pylist()
        self.cubes = self.sums.cubes(whole) if self.cubed else {}
        sums, trends = self.sums.moments(whole, None), {}
        for trend in self.trends:
            rows = [row for row in parts[trend].to_pylist() if self.shown(row["date"])]
            for by in (None, *self.by):
                trends[trend, by] = self.sums.moments(rows, by)
        if self.cluster is None:
            splits = {by: self.sums.moments(whole, by) for by in self.by}
        else:
            splits = {
                by: self.sums.moments(parts[f"cut_{at}"].to_pylist(), by)
                for at, by in enumerate(self.by, 1)
            }
            sums |= self.sums.of_clusters(parts["clusters_0"], None)
            for at, by in enumerate(self.by, 1):
                splits[by] |= self.sums.of_clusters(parts[f"clusters_{at}"], by)
        held = {(by, None): one for by, one in {None: sums, **splits}.items()}
        held |= {(by, trend): one for (trend, by), one in trends.items()}
        single = partial(single_precision, self.metrics, single=self.single())
        told = [note for (by, at), one in held.items() for note in single(one, by=by, trend=at)]
        return Summary(
            self.metrics,
            self.arms(),
            sums,
            splits,
            self.columns,
            {
                (metric.name, name, arm): units
                for metric in self.metrics
                if metric.covariate_missing != "refuse"
                if self.needs.get(metric.name, Needs()).moments
                for name in metric.covariates
                for arm, units in self.by_arm(f"none_{name}").items()
                if units
            },
            uptake=uptake_of(self.spec),
            trends=trends,
            days=self.days() if self.trends else (),
            notes=(*self.notes(), *told),
            source=self.source(),
            trigger=self.trigger(),
            segment_arms=self.segment_arms,
            waiting={
                Slice(one.metric.name, arm): units
                for m, one in enumerate(self.asked)
                if one.metric
                for arm, units in self.by_arm(f"open{m}").items()
            },
            control=self.spec.control,
        )

    def arms(self, word: str = "assigned") -> Arms:
        """The units, and clusters, that were assigned, or with "used" those whose trigger fired; the
        days of entry are known of the first alone.
        """
        every = word == "assigned"
        clusters = self.by_arm("clusters" if every else "clusters_used") if self.cluster else None
        return Arms(self.by_arm(word), clusters, entered=self.entered if every else None)

    def shown(self, day: date) -> bool:
        return True

    def days(self) -> tuple[date, ...]:
        raise NotImplementedError

    def notes(self) -> tuple[Note, ...]:
        return ()

    def single(self) -> set[str]:
        """The columns, or measures of columns, that hold floats of 32 bits."""
        raise NotImplementedError

    def trigger(self) -> Trigger | None:
        return None

    def source(self) -> str:
        """The names of the tables read."""
        return ", ".join(dict.fromkeys(map(name_of, self.tables)))


class _LazyTable(_UnitStatement):
    """An Ibis table with one row per unit, checked as a dataframe is and in that order."""

    def __init__(self, *given: object, control: bool = True) -> None:
        super().__init__(*given, control=control)
        data, spec = self.data, self.spec
        check_table("data", data)
        spec.names(control=self.compared)
        self.tables = [data]
        roles = {role: getattr(spec, role) for role in ("unit", "arm", "exposed", "date")}
        roles |= {"cluster": self.cluster, "uptake": self.uptake}
        self.columns = {role: name for role, name in roles.items() if name is not None}
        for role, name in self.columns.items():
            check_column(role, name, data)
        for name in self.by:
            check_column("by", name, data)
        check_spelling("metrics", self.named())
        for metric in self.metrics:
            for name in metric.columns:
                check_column("metrics", name, data, indexed=metric.index is not None)
            refuse_itself(metric)
        for need in self.needs.values():
            for name in {*need.columns} - {UPTAKE, TAKEN}:
                check_column("data", name, data)
        if self.uptake is not None and spec.date is None:
            if check_copied(data.columns, self.uptake):
                self.columns |= {"exposed_day": EXPOSED_DAY, "taken_day": TAKEN_DAY}
        self.fetched = self.fetched or spec.date is not None
        if self.fetched:
            return
        if self.uptake is not None:
            check_uptake_days(spec)
        self.check_types(data, self.named())
        held = {name: data[name] for name in self.named()}
        self.query = Statement(connection([data]))
        columns = {"arm": data[spec.arm], "counted": ibis.literal(True)}
        columns |= {} if self.cluster is None else {"cluster": data[self.cluster]}
        columns |= {} if spec.exposed is None else {"exposed": data[spec.exposed]}
        columns |= {} if spec.unit is None else {"unit": data[spec.unit]}
        if "taken_day" in self.columns:
            columns["taken_day"] = data[TAKEN_DAY]
        for name, value in held.items():
            columns |= {f"value_{name}": without_nan(value), f"in_{name}": ibis.literal(True)}
        self.units = self.query.step("units", data.select(**columns))
        self.facts = self._facts()

    def entry_day(self) -> object | None:
        if self.spec.exposed is None:
            return None
        found = self.units.exposed
        if found.type().is_timestamp() or found.type().is_date():
            # In UTC: a session has a clock of its own, on which a cast would take the day.
            return local_day(self.query.instant(found), timedelta(0))
        if found.type().is_string():
            return ibis.ifelse(found.like("____-__-__%"), found.left(10), found)
        if not found.type().is_numeric():
            return ibis.null("int64")
        fits = found.between(-MOST_DAYS, MOST_DAYS)
        return ibis.ifelse(fits, found, ibis.null(found.type())).floor()

    def _facts(self) -> object:
        units = self.units
        found = {"rows": units.count(), "no_arm": units.arm.isnull().sum()}
        if self.spec.unit is not None:
            found |= {"units": units.unit.nunique(), "no_unit": units.unit.isnull().sum()}
        if self.uptake is not None:
            found |= self._of_uptake()
            if "taken_day" in units.columns:
                took = number(units, self.uptake) == 1.0
                found["apart"] = units.count(where=units.taken_day.isnull() == took)
        facts = units.aggregate(**found)
        return facts if self.cluster is None else facts.cross_join(_split(units))

    def rows(self) -> tuple[pa.Table, Spec]:
        return self.fetching().run(), self.spec

    def fetching(self) -> Statement:
        """The statement for the rows of the columns that an analysis needs."""
        query = Statement(connection([self.data]))
        # The day of exposure marks a copy of a log, which the checks of its rows must know.
        day = [EXPOSED_DAY] if EXPOSED_DAY in self.data.columns else []
        names = dict.fromkeys([*self.columns.values(), *self.named(), *day])
        query.step("rows", self.data.select(*names))
        return query

    def reading(self) -> Reading:
        """The analysis of the columns it needs, fetched."""
        found = read_table(*self.rows(), self.needs)
        return replace(found, backend=None, source=self.source())

    def check(self) -> None:
        fact, spec, column = self.fact, self.spec, self.columns
        if fact.get("no_unit"):
            self._lacking("unit", fact["no_unit"], "a unit in every row")
        if self.uptake is not None:
            refuse_uptake(self.uptake, fact["odd_uptake"], fact["empty_uptake"])
            if fact.get("apart"):
                refuse_copy(self.uptake, f"it disagrees with {TAKEN_DAY!r}", fact["apart"])
        self.check_infinite("a number or a null for each infinite {!r}")
        if fact["no_arm"]:
            self._lacking("arm", fact["no_arm"], "the table without the rows whose arm is null")
        if spec.unit is not None and fact["units"] < fact["rows"]:
            find = f"data.filter(ibis._.count().over(group_by={column['unit']!r}) > 1)"
            details = {"repeated_rows": fact["rows"] - fact["units"], "find": find}
            route = one_row_each(
                "a table with one row per unit", getattr(spec.design, "cluster", None)
            )
            refuse(
                "duplicate_units", field="unit", value=column["unit"], route=route, details=details
            )
        self.check_arms()
        for metric in self.metrics:
            for name in metric.measured:
                if metric.missing == "refuse" and (rows := self.total(f"none_{name}")):
                    self._lacking("metrics", rows, *value_routes(metric, self.data.columns), name)
        self.check_binary()
        self.check_clusters()

    def single(self) -> set[str]:
        return {name for name, kind in self.data.schema().items() if kind.is_float32()}

    def _lacking(
        self, role: str, rows: int, route: str, reason: str | None = None, name: str | None = None
    ) -> None:
        value, details = name or self.columns[role], {"rows": rows}
        refuse(
            "missing_values", field=role, value=value, route=route, reason=reason, details=details
        )

    def arms(self, word: str = "assigned") -> Arms:
        mixed = None if self.spec.unit is None else 0
        return replace(super().arms(word), unassigned=0, mixed=mixed)


class _Exposed(_UnitStatement):
    """An `Exposures`: the units it enrols, each with its measures."""

    reader = UnitSteps  # what makes a row per unit; warehouse/site.py has one of its own
    counted_from = "from their first trigger on"  # a trigger's units

    def __init__(self, *given: object, control: bool = True) -> None:
        super().__init__(*given, control=control)
        said, spec = self.data, self.spec
        spec.names(said.declares, control=self.compared)
        for metric in self.metrics:
            self._check_metric(metric)
        self.found = self.reader(
            said,
            self.named(),
            cluster=self.cluster,
            uptake=self.uptake and (self.uptake, getattr(spec.design, "uptake_days", None)),
            fetched=self.fetched,
        )
        self.steps = [name for name in self.found.windows if name not in self.found.names]
        read = (*self.found.sources, *self.found.promises)
        self.tables = [said.table, *(one.table for one in read)]
        own = {*self.found.names} - {*said.measures, DAY}
        self.check_types(said.table, own)
        self.told = self.uptake in own  # by a column of the log, at exposure
        self.query, self.units = self.found.query, self.found.table
        self.columns = dict(said.declares) | ({"cluster": self.cluster} if self.cluster else {})
        if self.fetched and spec.trend is not None:
            route = "without trend="
            reason = "a value of every unit is read once, not for every day"
            refuse("unsupported", field="trend", value=spec.trend, route=route, reason=reason)
        self.facts = self._facts()

    def _check_metric(self, metric: Metric) -> None:
        """Refuse what a measure says already, and a covariate or outcome of the wrong time."""
        refuse_itself(metric)
        if metric.days is not None or metric.band is not None:
            self._check_window(metric)
        if metric.missing == "zero":  # "skip" is what is done anyway
            route = "missing='zero' on the measure, without missing= on the metric"
            reason = "a unit without events counts as 0 already, and an open window is no 0"
            refuse(
                "conflicting_option",
                field="missing",
                value=metric.missing,
                route=route,
                reason=reason,
            )
        for name in metric.columns:
            one = self.data.measures.get(name)
            if one is None:
                continue
            before = name in (*metric.covariates, *metric.before)
            if before == is_outcome(one):
                side = "before" if before else "after"
                route = f"a measure of what happened {side} exposure"
                route += ", with pre_days=" if side == "before" else ", without pre_days="
                reason = "a covariate must be known before exposure, an outcome comes after it"
                refuse(
                    "conflicting_option", field="metrics", value=name, route=route, reason=reason
                )
            if self.spec.sequential is not None and is_outcome(one) and one.after is None:
                route = f"incr.measure.{one.kind}(..., days=<days after exposure>)"
                field, value = "days", None
                if one.first > 0:
                    route = f"incr.measure.{one.kind}(..., band=({one.first}, <the first day left out>))"
                    field, value = "band", one.first
                reason = "a total that never ends is never final"
                refuse("unsupported", field=field, value=value, route=route, reason=reason)
            if self.spec.trend == "daily" and one.first > 0:
                route = f"trend='cumulative' or by={DAY!r} without trend="
                refuse(
                    "unsupported", field="trend", value=self.spec.trend, route=route, reason=LATER
                )
            open_band = one.first > 0 and one.after is None
            if self.spec.trend and open_band and self.spec.trend != "cumulative":
                route = "trend='cumulative' or a band with an end"
                refuse("unsupported", field="trend", value=self.spec.trend, route=route)

    def _check_window(self, metric: Metric) -> None:
        """Refuse a window the metric asks that a measured column does not have: a column of the
        log has none, and a measure has its own.
        """
        field = "days" if metric.days is not None else "band"
        asked = (0, metric.days) if field == "days" else tuple(metric.band)
        spelled, value = _spelled(*asked), getattr(metric, field)
        for name in metric.measured:
            if name in metric.before:
                continue
            one = self.data.measures.get(name)
            if one is None:
                if name not in (*self.data.table.columns, DAY):
                    continue  # no such name: the reader refuses it with the names there are
                route = f"{written(metric)} without {field}=, or a measure made with {spelled}"
                if made_by(metric) == "retention":  # it takes no call without band=
                    route = f"a measure made with {spelled}, or incr.mean({name!r}, ...) "
                    route += "for the column as it is"
                reason = f"{name!r} is a column of the log, which has no window"
                refuse("conflicting_option", field=field, value=value, route=route, reason=reason)
            if (one.first, one.after) != asked:
                route = f"{written(metric)} of a measure made with {spelled}"
                if name == self.uptake and field == "days":  # its days are the design's
                    route = f"{written(metric)} without days="
                counts = _spelled(one.first, one.after)
                reason = f"the metric asks {spelled}, and {name!r} counts {counts}"
                refuse("conflicting_option", field=field, value=value, route=route, reason=reason)

    def _facts(self) -> object:
        """One row: how far the tables are loaded, and the units that no arm can have."""
        seen, units = self.found.seen, self.units
        found = seen.aggregate(
            seen=seen.count(), mixed=seen.mixed.sum(), unassigned=seen.unassigned.sum()
        )
        about = {"first_day": units.start_day.min(), "last_day": units.start_day.max()}
        if self.cluster is not None:
            about["relabelled"] = units.count(where=units.labels > 1)
            found = found.cross_join(_split(units))
        if self.told:
            about |= self._of_uptake()
        found = found.cross_join(units.aggregate(**about))
        log, day = self.found.log, local_day(self.found.log.exposed, self.data.offset)
        here = day >= ibis.literal(self.data.start)
        here &= True if self.data.end is None else day <= ibis.literal(self.data.end)
        torn = log.exposed.isnull() | (log.unit.isnull() & here)
        found = found.cross_join(log.aggregate(torn=log.count(where=torn)))
        early = self.found.first.exposed_day < ibis.literal(self.data.start)
        found = found.cross_join(self.found.first.aggregate(early=early.sum()))
        for at, rows in self.found.matched.items():
            found = found.cross_join(rows.aggregate(**{f"matched_{at}": rows.count()}))
        return self.found.with_promises(found.cross_join(self.found.loaded))

    def by_day(self, trend: str) -> object:
        return self.found.by_day(trend)

    def entry_day(self) -> object:
        return self.units.exposed_day

    def check(self) -> None:
        said, fact = self.data, self.fact
        refuse_conflicting(said, fact)
        if self.cluster is not None:
            refuse_relabelled(self.cluster, fact["relabelled"])
        self.check_clusters()
        for name in self.found.windows:
            refuse_gaps(said.measures[name], name, int(self.total(f"gaps_{name}")))
        if not self.arm_rows and self.spec.sequential is None:  # a first look may come too early
            reason = "no unit was exposed in these days"
            route = "start=, end= and exposures that hold this experiment's units"
            refuse("too_few_arms", field="start", value=said.start, route=route, reason=reason)
        self.found.check_promises(self.fact)
        self.check_arms()
        if self.told:
            refuse_uptake(self.uptake, fact["odd_uptake"], fact["empty_uptake"])
        self.check_infinite("events with finite numbers for the measure {!r}")
        self.check_binary()
        silent = [arm for arm, units in self.by_arm("used").items() if not units]
        if said.trigger is not None and silent:
            reason = (
                "a trigger that no unit of an arm fires is the treatment, not a choice of units"
            )
            route = "without trigger= or a trigger that fires in every arm"
            seen = fact[f"edge_{self.found.source(said.trigger)}"]
            details = {"last_day_of_trigger": str(seen)}
            refuse(
                "too_few_arms",
                field="trigger",
                value=silent[0],
                route=route,
                reason=reason,
                details=details,
            )

    def arms(self, word: str = "assigned") -> Arms:
        fact = self.fact
        found = super().arms(word)
        if word == "assigned":
            counts = {name: int(fact[name] or 0) for name in ("mixed", "unassigned")}
            return replace(found, **counts)
        return found

    def shown(self, day: date) -> bool:
        return self.fact["horizon"] is not None and day <= self.fact["horizon"]

    def days(self) -> tuple[date, ...]:
        first, last = self.fact["first_day"], self.fact["horizon"]
        span = (last - first).days + 1 if first and last else 0
        return tuple(first + timedelta(days=n) for n in range(span))

    def edge(self, metric: Metric) -> date | None:
        """The last day a metric's windows are judged on."""
        own = [self.data.measures.get(name) for name in metric.columns]
        edges = [self.found.edge(one, self.fact) for one in own if one and is_outcome(one)]
        return min(filter(None, edges), default=None)

    def trigger(self) -> Trigger | None:
        said = self.data
        if said.trigger is None:
            return None
        known = said.observed_through != LATEST
        days = {}
        for metric in self.metrics:
            if (seen := self.edge(metric)) is not None:
                days[metric.name] = (seen, seen if known else None)
        through = None
        if known:
            midnight = datetime.combine(said.observed_through, datetime.min.time(), UTC)
            through = midnight + timedelta(days=1) - said.offset
        feeds = {name_of(events.table): through for events in self.found.sources}
        return Trigger(self.arms("used"), days, feeds)

    def single(self) -> set[str]:
        read = {name: one for name, one in self.data.measures.items() if one.column is not None}
        kinds = {name: one.events.table[one.column].type() for name, one in read.items()}
        return {name for name, kind in kinds.items() if kind.is_float32()}

    def notes(self) -> tuple[Note, ...]:
        """Who was left out, and tables without a row (§5)."""
        fact, found = self.fact, []
        if self.data.trigger is not None:
            assigned, picked = (self.by_arm(word) for word in ("assigned", "used"))
            message = f"counted: {sum(picked.values()):,} of {sum(assigned.values()):,} assigned, "
            message += f"{self.counted_from}; without the trigger everyone assigned is counted"
            details = {"units": picked, "assigned": assigned}
            found.append(Note("only_triggered", message, details=details))
        apart = {name: int(fact[name] or 0) for name in ("mixed", "unassigned")}
        if any(apart.values()):
            message = f"units left out: {apart['mixed']:,} with rows of two arms, "
            message += f"{apart['unassigned']:,} without an arm"
            found.append(Note("conflicting_units", message, details=apart))
        if torn := int(fact["torn"] or 0):
            said = self.data
            message = f"{torn:,} rows of the exposures have no {said.unit!r} or no "
            message += f"{said.exposed!r}, and are left out"
            found.append(Note("exposures_torn", message, details={"rows": torn}))
        if early := int(fact["early"] or 0):
            message = (
                f"{early:,} units were exposed before {self.data.start} already, and are left out"
            )
            found.append(Note("exposed_before_start", message, details={"units": early}))
        units = self.by_arm("used")
        if self.spec.sequential is None:  # each metric tells of the units its own window holds
            waiting = [
                (one.metric, self.by_arm(f"open{m}"))
                for m, one in enumerate(self.asked)
                if one.metric is not None
            ]
        else:  # a look leaves out a unit waiting for any metric: one note, on the longest window
            measures = self.found.measures
            ones = [one for one in self.asked if one.metric is not None]
            longest = max(ones, key=partial(_window_end, measures=measures), default=None)
            waiting = [] if longest is None else [(longest.metric, self.by_arm("open_all"))]
        for metric, left in waiting:
            if note := not_over(metric, left, units):
                found.append(note)
        others = [
            at for at in self.found.matched if fact[f"held_{at}"] > fact[f"matched_{at}"] == 0
        ]
        for at in others:
            table, events = name_of(self.found.sources[at].table), int(fact[f"held_{at}"])
            message = f"none of the {events:,} events in {table!r} belongs to an enrolled unit: a "
            message += "wrong id column, a filter, or an experiment too young to have events"
            details = {"table": table, "measure": None, "events": events}
            found.append(Note("no_events", message, details=details))
        for name, measure in self.found.windows.items():
            if self.found.source(measure) in others:
                continue
            if not self.total(f"events_{name}"):
                at = self.found.source(measure)
                empty = fact[f"last_{at}"] is None
                table = name_of(self.found.sources[at].table)
                message = f"no event of {name!r} falls into its days for any unit"
                if empty:
                    message = f"the events table of {name!r} has no rows, so no day of it is over"
                details = {"table": table, "measure": name, "events": 0}
                found.append(Note("no_events", message, details=details))
            if measure.missing == "skip" and (events := int(self.total(f"skipped_{name}"))):
                message = f"{events:,} events without {measure.column!r} are left out of {name!r}"
                details = {"measure": name, "column": measure.column, "events": events}
                found.append(Note("events_skipped", message, details=details))
        found.extend(self._unordered_steps())
        return (*found, *self._ending())

    def _unordered_steps(self) -> list[Note]:
        """Ratios whose numerator may come before its denominator, so they can pass 1."""
        found: list[Note] = []
        for metric in self.metrics:
            pair = [self.data.measures.get(name) for name in metric.measured]
            if metric.kind != "ratio" or any(one is None or one.kind != "occurred" for one in pair):
                continue
            (top, under), (numerator, denominator) = pair, metric.measured
            if any(same(step, under) for step in earlier(top)):
                continue
            if any(same(step, top) for step in earlier(under)):
                message = (
                    f"{denominator!r} comes after {numerator!r}: name the steps in the order they "
                    "happen"
                )
            else:
                message = f"nothing in these measures says that {numerator!r} comes after "
                message += f"{denominator!r}: if it is a later step, give it after=; else check "
                message += "that the ratio cannot pass 1"
            details = {"numerator": numerator, "denominator": denominator}
            found.append(Note("steps_unordered", message, metric.name, details=details))
        return found

    def _ending(self) -> list[Note]:
        """What each table's days do to the units: where it stops, and dates without a time."""
        fact, said, found = self.fact, self.data, []
        for at, events in enumerate(self.found.sources):
            name = name_of(events.table)
            outcomes = [
                one
                for one in self.found.measures.values()
                if at in self.found.tables(one) and is_outcome(one)
            ]
            last, edge = fact[f"last_{at}"], fact[f"edge_{at}"]
            if later := int(fact[f"future_{at}"] or 0):
                message = (
                    f"{later:,} events in {name!r} are of days that are not here yet, and are "
                )
                message += "left out"
                found.append(
                    Note("events_in_future", message, details={"table": name, "events": later})
                )
            ends = [
                said.observed_through
                if one.after is None
                else min(said.observed_through, fact["last_day"] + timedelta(days=one.last))
                for one in outcomes
                if said.observed_through != LATEST and fact["last_day"]
            ]
            if last and edge and ends and edge < max(ends):
                message = (
                    f"the last event in {name!r} is of {last}, so its days count up to {edge} "
                )
                message += (
                    f"and not to {said.observed_through}, and users whose days end later are left out. "
                    "If it holds one kind of event of a longer log, give all measures one "
                    "incr.measure.Events of the whole log, and pick the kind with where=: the days "
                    "are then complete as far as the log goes"
                )
                details = {"table": name, "last_event": str(last), "last_day": str(edge)}
                found.append(Note("events_end_early", message, details=details))
            if outcomes and (self.found.dated[at] or self.found.dated_start):
                message = (
                    f"events in {name!r} on the day of exposure all count as after it: a date "
                )
                message += "has no time"
                found.append(Note("exposure_day_whole", message, details={"table": name}))
        return found

    def rows(self) -> tuple[pa.Table, Spec]:
        self.ask()
        rows = self.answer()["units"]
        if self.spec.sequential is not None:
            self.check_rowless(rows)
        said = self.data
        names = {said.unit: "unit", said.arm: "arm", said.exposed: "exposed"}
        names |= {} if self.cluster is None else {self.cluster: "cluster"}
        names |= {} if self.uptake is None else {DAY: "exposed_day", TAKEN_DAY: "taken_day"}
        names |= {name: f"value_{name}" for name in self.found.names}
        added = {
            name
            for name, one in self.found.windows.items()
            if one.kind in ("total", "average", "daily_average")
        }
        frame = pa.table(
            {
                name: _shortened(rows[column]) if name in added else rows[column]
                for name, column in names.items()
            }
        )
        # A unit whose window is not over, or without a value, is left out of that metric alone; the
        # days of uptake have been counted.
        spec = self.spec.replace(arm=said.arm, unit=said.unit, exposed=said.exposed)
        # The measures have counted their windows, and a row per unit has no day to count one by.
        metrics = [replace(one, days=None, band=None) for one in self.metrics]
        if spec.sequential is None:
            metrics = [replace(one, missing="skip") for one in metrics]
        spec = spec.replace(metrics=metrics)
        if self.uptake is not None:
            spec = spec.replace(design=replace(spec.design, uptake_days=None))
        return frame, spec

    def check_rowless(self, rows: pa.Table) -> None:
        """Refuse an empty value at a look, naming what runs: `missing=` is no way out of it here."""
        for metric in self.metrics:
            for name in metric.measured if metric.missing == "refuse" else ():
                one = self.data.measures.get(name)
                if one is None or not (gone := rows[f"value_{name}"].null_count):
                    continue
                route, changes = _rowless_route(metric, name, one)
                reason = "a unit without a row has no value here, and a look may not leave out "
                reason += "a user whose days are over" + changes
                details = {"rows": gone}
                refuse(
                    "missing_values",
                    field="metrics",
                    value=name,
                    route=route,
                    reason=reason,
                    details=details,
                )

    def reading(self) -> Reading:
        """The analysis of a row per unit, fetched."""
        found = read_table(*self.rows(), self.needs)
        planned = found.arms
        arms = replace(self.arms(), shares=planned.shares, scheme=planned.scheme)
        units = {arm: arms.units.get(arm, 0) for arm in planned.units}
        arms = replace(arms, units=units, unchecked=planned.unchecked)
        return replace(
            found,
            arms=arms,
            notes=told_once((*self.notes(), *found.notes), clustered=arms.clusters is not None),
            backend=None,
            source=self.source(),
            trigger=triggered(self.trigger(), arms),
            segment_arms=split_arms(self.segment_arms, self.spec.by),
        )


def _rowless_route(metric: Metric, name: str, one: Measure) -> tuple[str, str]:
    """A route that gives every user a value, and what it changes."""
    first = ", from the first look on"
    if one.kind not in UNDEFINED:
        zero = "; with no_rows='zero' a user without a row counts as 0, also in a minimum"
        return f"incr.measure.{one.kind}(..., no_rows='zero') on the measure {name!r}{first}", zero
    kept = {*metric.measured} - {*metric.before}  # a fit needs one of these
    if metric.index is not None and (name in metric.before or len(kept) > 1):
        return written(metric, other=name) + first, ""
    if metric.kind == "mean" and metric.cap is None and metric.floor is None:
        route = f"incr.ratio of incr.measure.total and incr.measure.count of {one.column!r} "
        changes = "; the ratio is the average over all rows, so a user with more rows counts "
        changes += "more, and the average per user cannot be read at a look"
        return f"{route}with the options of {name!r}{first}", changes
    return "without this metric, or read it once without sequential=", ""


def _shortened(values: pa.ChunkedArray) -> np.ndarray:
    """Sums to 15 digits: rows added in another order differ in the last ones, and two units with
    the same total must stay equal where units are ranked (§3.5).
    """
    value = values.to_numpy()
    size = np.abs(value)
    fits = (size > 1e-7) & (size < 1e14)  # where the power of ten is a whole number, held exactly
    small = value[fits]
    power = 10.0 ** (14 - np.floor(np.log10(np.abs(small))))
    found = value.copy()
    found[fits] = np.rint(small * power) / power
    return found


def _split(units: object) -> object:
    """One row: how many clusters have units in two arms."""
    clusters = units.group_by("cluster").aggregate(arms=units.arm.nunique())
    return clusters.filter(clusters.arms > 1).aggregate(split=ibis._.count())


def statement(data: object, spec: Spec, needs: Mapping[str, Needs]) -> str:
    """The SQL that `read` sends."""
    source = _source(data, spec, needs, split_by(None, spec), (spec.trend,) if spec.trend else ())
    if source.fetched and isinstance(source, _LazyTable):
        return source.fetching().sql()
    source.ask()
    return source.query.sql()


def site(data: Exposures, spec: Spec) -> tuple[Reading, dict[str, float], tuple[date, date | None]]:
    """The sums per arm and the totals of the whole site, for `incr.sitewide`."""
    from increment.warehouse.site import read_site  # it reads this file

    return read_site(data, spec)


def _entered(counts: pa.Table) -> dict[tuple[float, str], int]:
    """`Arms.entered` from the units by day and arm; empty unless every one of them has a day."""
    if not len(counts) or len(counts) == MOST_COUNTED:
        return {}
    days = entry_days(nw.from_native(counts["entered"], series_only=True))
    if days is None:
        return {}
    rows = zip(
        days.tolist(), counts["arm"].to_pylist(), counts["assigned"].to_pylist(), strict=True
    )
    return {(day, label(arm)): units for day, arm, units in rows}
