"""From a log of exposures and tables of events to one row per unit, or per unit and day.

Section numbers are those of docs/development/methods/warehouse_reader.md.
"""

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from functools import reduce
from operator import and_, or_

import ibis

from increment.analysis import needs_of
from increment.cells import TAKEN, UPTAKE
from increment.errors import refuse
from increment.segments import split_by
from increment.spec import Spec
from increment.stored import TAKEN_DAY, connection
from increment.warehouse.exposures import DAY, LATEST, Exposures
from increment.warehouse.measure import (
    Events,
    Measure,
    counts_from_zero,
    earlier,
    followed,
    plain_occurred,
    same,
)
from increment.warehouse.statement import Statement, check_column, check_spelling, local_day

NEVER = date(1, 1, 1)
ANCHORS = ("exposed", "exposed_day", "start", "start_day")
STATES = {"rows": "sum", "sum": "sum", "low": "min", "high": "max"}  # and how days add up
SLACK = timedelta(days=1)  # some clock is that far ahead of UTC: an event later than this is wrong


class UnitSteps:
    """The steps up to a row per unit: who is enrolled, how far each table is loaded, the values.

    `table` has the unit's `unit`, `arm`, `exposed` and `exposed_day`, whether its trigger fired as
    `counted`, and for each of `names`: `value_<name>`; `in_<name>`, whether the unit counts for it;
    and `gaps_<name>`, how many of its rows have a null that no rule explains.
    """

    def __init__(
        self,
        said: Exposures,
        names: Iterable[str],
        *,
        cluster: str | None = None,
        uptake: tuple[str, int | None] | None = None,
        fetched: bool = False,
    ) -> None:
        self.said, self.names = said, tuple(dict.fromkeys(names))
        self.cluster, self.uptake, self.fetched = cluster, uptake, fetched
        check_spelling("metrics", self.names)
        known = tuple(dict.fromkeys((*said.measures, *said.table.columns, DAY)))
        for name in self.names:
            if name not in known:
                route = "the name of a measure or of a column of the exposures"
                refuse("unknown_column", field="metrics", value=name, allowed=known, route=route)
        if cluster is not None:
            check_column("cluster", cluster, said.table)
        named = {name: said.measures[name] for name in self.names if name in said.measures}
        self.measures = followed(named, said.measures)
        took_up = uptake[0] if uptake else None
        if took_up in self.measures:
            took = self.measures[took_up]
            _check_uptake(took_up, took)
            if any(same(step, took) for one in self.measures.values() for step in earlier(one)):
                route = "a measure of its own with days=, without after= naming the uptake measure"
                reason = "a step cannot follow the uptake measure"
                refuse("invalid_option", field="uptake", value=took_up, route=route, reason=reason)
        # The measures that add up the rows of a window: after the unit's start, or before exposure.
        self.windows = {
            name: one
            for name, one in self.measures.items()
            if one.kind != "latest" and name != took_up
        }
        self.promises = tuple(
            dict.fromkeys(promise for one in self.measures.values() for promise in one.promises)
        )
        self.sources = self._sources()
        held = connection([said.table, *(one.table for one in self.sources)])
        self.query = Statement(held, said.offset)
        # Of a table by date no row says whether it came before an exposure of the same day.
        self.dated = [one.table[one.time].type().is_date() for one in self.sources]
        self.dated_log = said.table[said.exposed].type().is_date()
        self.dated_start = self.dated_log
        if said.trigger is not None:
            self.dated_start |= self.dated[self.source(said.trigger)]
        self.loaded = self._loaded()
        self.seen, self.enrolled = self._enrolled()
        self.matched: dict[int, object] = {}  # by table with a window: its rows of enrolled units
        self.rows_of: dict[int, object] = {}  # by table: its rows that a measure reads
        self.reach: dict[int, object] = {}  # by id of a step: where each unit reached it
        self.days = [self._days(at) for at in range(len(self.sources))]
        self.table = self._units()

    def with_promises(self, row: object) -> object:
        """A table of one row with what each promise of the measures counts beside it."""
        for at, promise in enumerate(self.promises):
            row = row.cross_join(promise.counts(self).rename(f"promise_{at}_{{name}}"))
        return row

    def check_promises(self, fact: Mapping[str, object]) -> None:
        """Refuse tables that break a promise, by the counts of `with_promises`."""
        for at, promise in enumerate(self.promises):
            own = f"promise_{at}_"
            promise.check(
                {
                    name.removeprefix(own): int(held or 0)
                    for name, held in fact.items()
                    if name.startswith(own)
                }
            )

    # Which tables, and how far each is loaded

    def _sources(self) -> list[Events]:
        """The events tables behind the measures, each once."""
        found: dict[tuple, Events] = {}
        wanted = [*self.measures.values(), *filter(None, [self.said.trigger])]
        for measure in wanted:
            found.setdefault((measure.events.table.op(), measure.events.time), measure.events)
        return list(found.values())

    def source(self, measure: Measure) -> int:
        """The place of a measure's table in `sources`."""
        sought = measure.events.table.op(), measure.events.time
        return [(one.table.op(), one.time) for one in self.sources].index(sought)

    def _loaded(self) -> object:
        """One row: for each table the day of its last row, and the last day it is complete, through
        which its rows count and a window on it can be over (§2.3); `horizon` is the latest of these.
        """
        said, found = self.said, []
        through = None if said.observed_through == LATEST else said.observed_through
        # Rows of a later day are mistakes, and would make the table look complete.
        today = (datetime.now(UTC) + said.offset + SLACK).date()
        today = ibis.literal(max(today, through) if through else today)
        for at, events in enumerate(self.sources):
            day = local_day(self.query.instant(events.table[events.time]), said.offset)
            last = {f"last_{at}": day.max(where=day <= today), f"future_{at}": (day > today).sum()}
            last[f"held_{at}"] = events.table.count()
            found.append(self.query.step(f"loaded_{at}", events.table.aggregate(**last)))
        if not found:
            return self.query.step(
                "loaded", ibis.literal(through, "date").name("horizon").as_table()
            )
        one = reduce(lambda left, right: left.cross_join(right), found)
        edges = {f"edge_{at}": self._complete(one[f"last_{at}"]) for at in range(len(found))}
        one = self.query.step("complete", one.mutate(**edges))
        never = ibis.literal(NEVER)  # not every warehouse's GREATEST passes over a null
        horizon = ibis.greatest(*(one[name].coalesce(never) for name in edges)).nullif(never)
        return self.query.step("loaded", one.mutate(horizon=horizon))

    def _complete(self, last: object) -> object:
        """The last day that is over in a table whose last row is of a day. The day a table stops on
        may be a part of one, unless the user says that it is whole.
        """
        said, before = self.said, _days_later(last, -1)
        if said.observed_through != LATEST:
            through = ibis.literal(said.observed_through)
            return ibis.ifelse(last >= through, through, before)
        if said.observation_end is None:
            return before
        ends = ibis.literal(said.observation_end)
        return ibis.ifelse(before > ends, ends, before)

    # Who is enrolled

    def _enrolled(self) -> tuple[object, object]:
        """The units first seen in the enrolment window, and those of them in one arm, each with its
        first exposure and the instant its outcomes start (§2.1).
        """
        said, log, step = self.said, self.said.table, self.query.step
        own = {
            f"value_{name}": log[name]
            for name in self.names
            if name not in said.measures and name != DAY
        }
        own |= {} if self.cluster is None else {"cluster": log[self.cluster]}
        at = self.query.instant(log[said.exposed])
        log = step("log", log.select(unit=log[said.unit], arm=log[said.arm], exposed=at, **own))
        self.log, day = log, local_day(log.exposed, said.offset)
        known = [log.unit.notnull(), log.exposed.notnull()]
        known += [] if said.end is None else [day <= ibis.literal(said.end)]
        log = step("exposures", log.filter(*known))
        found = {
            "arm": log.arm.min(),
            "mixed": log.arm.nunique() > 1,
            "unassigned": log.arm.isnull().any(),
            "exposed": log.exposed.min(),
        }
        found |= {} if self.cluster is None else {"labels": log.cluster.nunique()}
        units = step("first", log.group_by("unit").aggregate(**found))
        if own:
            first = log.join(units.select("unit", "exposed"), ["unit", "exposed"])
            values = {name: first[name].min() for name in own}
            units = _joined(units, step("first_rows", first.group_by("unit").aggregate(**values)))
        self.first = step(
            "first_days", units.mutate(exposed_day=local_day(units.exposed, said.offset))
        )
        seen = step("seen", self.first.filter(self.first.exposed_day >= ibis.literal(said.start)))
        units = seen.filter(~seen.mixed, ~seen.unassigned).drop("mixed", "unassigned")
        units = units.cross_join(self.loaded)
        if said.trigger is None:
            units = units.mutate(start=units.exposed)
        else:
            units = _joined(units, self._triggered(step("assigned", units)))
        units = units.mutate(start_day=local_day(units.start, said.offset))
        return seen, step("enrolled", units.mutate(counted=units.start.notnull()))

    def _triggered(self, units: object) -> object:
        """When each unit's trigger first fired, at or after its exposure (§2.6)."""
        rows, at = self._rows("trigger", self.said.trigger), self.source(self.said.trigger)
        found = rows.join(units.select("unit", "exposed", "exposed_day", edge=f"edge_{at}"), "unit")
        day = local_day(found["at"], self.said.offset)
        found = found.filter(~self._before(at, found, day), day <= found.edge)
        return self.query.step(
            "triggered", found.group_by("unit").aggregate(start=found["at"].min())
        )

    def _rows(self, name: str, measure: Measure) -> object:
        """The rows of events that one measure counts, whatever their time."""
        table, events = measure.events.table, measure.events
        value = {} if measure.column is None else {"value": without_nan(table[measure.column])}
        at = self.query.instant(table[events.time])
        rows = table.filter(_counts(measure, table)).select(
            unit=table[self.said.unit], at=at, **value
        )
        return self.query.step(
            f"{name}_rows", rows.filter(rows.unit.notnull(), rows["at"].notnull())
        )

    # Their values

    def _table_rows(self, at: int) -> object:
        """A table's rows that a measure reads, by unit: their day and instant, whether each is after
        the start, and the columns of the measures. Kept, since a step reads the same rows.

        `since` counts days from the start, and before exposure from the exposure day, which has rows
        on both sides; `after` tells them apart.
        """
        if at in self.rows_of:
            return self.rows_of[at]
        measures = {name: one for name, one in self.windows.items() if self.source(one) == at}
        events, step = self.sources[at], self.query.step
        table, columns = events.table, {}
        for name, one in measures.items():
            columns[f"fits_{name}"] = _fits(one, table)
            if one.column is not None:
                value = without_nan(table[one.column])
                columns[f"null_{name}"] = value.isnull()
                if one.kind == "distinct":
                    kind = value.type()
                    zero = ibis.literal(False) if kind.is_boolean() else ibis.literal(0).cast(kind)
                    columns[f"value_{name}"] = (
                        value.coalesce(zero) if one.missing == "zero" else value
                    )
                elif one.kind not in ("count", "occurred"):
                    columns[f"value_{name}"] = as_float(value)
        at_ = self.query.instant(table[events.time])
        rows = step(f"events_{at}", table.select(unit=table[self.said.unit], at=at_, **columns))
        rows = rows.join(self.enrolled.select("unit", *ANCHORS, edge=f"edge_{at}"), "unit")
        rows = step(f"own_{at}", rows.mutate(day=local_day(rows["at"], self.said.offset)))
        self.matched[at] = rows
        whole = self.dated[at] or self.dated_start
        before = self._before(at, rows, rows.day)
        after = ~before & (rows.day >= rows.start_day if whole else rows["at"] > rows.start)
        rows = rows.filter(before | (after & (rows.day <= rows.edge)))
        since = ibis.ifelse(
            after,
            rows.day.delta(rows.start_day, unit="day"),
            rows.day.delta(rows.exposed_day, unit="day"),
        )
        found = {"after": after, "since": since, "day": rows.day, "at": rows["at"]}
        rows = step(f"dated_{at}", rows.select("unit", *columns, **found))
        self.rows_of[at] = rows
        return rows

    def _days(self, at: int) -> object | None:
        """What a table holds by unit and day, for the measures that add up its rows: how many rows,
        and their sum or extreme. A step counts only from the day and moment it was reached after
        the step before.
        """
        measures = {name: one for name, one in self.windows.items() if self.source(one) == at}
        if not measures:
            return None
        step, rows = self.query.step, self._table_rows(at)
        for name, one in measures.items():
            if one.follows is not None:
                rows = step(f"ordered_{at}_{name}", self._ordered(name, one, rows))
        rows = rows.filter(reduce(or_, [_inside(one, rows) for one in measures.values()]))
        apart = [name for name, one in measures.items() if one.kind == "distinct"]
        if apart:
            rows = step(f"marked_{at}", rows.mutate(**self._first_of_value(rows, apart)))
        found = {}
        for name, one in measures.items():
            fits = self._counting(name, one, rows)
            if one.column is not None and one.missing != "zero":
                word = "gaps" if one.missing == "refuse" else "skipped"
                gone = rows[f"null_{name}"]
                found[f"{word}_{name}"] = rows.count(where=rows[f"fits_{name}"] & gone)
            found[f"rows_{name}"] = rows.count(where=fits)
            if one.kind == "distinct":
                found[f"sum_{name}"] = rows.count(where=rows[f"new_{name}"])
                found[f"each_{name}"] = rows[f"value_{name}"].nunique(where=fits)
            elif f"value_{name}" in rows.columns:
                value = rows[f"value_{name}"].coalesce(0.0)
                found |= self._summed(name, one, value, fits)
        by_day = rows.group_by("unit", "after", "since").aggregate(**found)
        return step(f"days_{at}", by_day)

    def _counting(self, name: str, measure: Measure, rows: object) -> object:
        """Whether a row counts for a measure: it fits, and its value is not a null that counts out."""
        fits = rows[f"fits_{name}"]
        if measure.column is None or measure.missing == "zero":
            return fits
        return fits & ~rows[f"null_{name}"]

    def _ordered(self, name: str, measure: Measure, rows: object) -> object:
        """Rows of which those fit a step that came at or after where its unit reached the step
        before: by day, and by moment where the row has a time and the chain knows one.
        """
        if measure.follows is None:
            return rows
        before = self._reached(measure.follows)
        day, at = f"rday_{name}", f"rat_{name}"
        rows = _joined(rows, before.select("unit", **{day: before.day, at: before["at"]}))
        ordered = rows.day >= rows[day]
        if not self.dated[self.source(measure)]:
            ordered &= rows[at].isnull() | (rows["at"] >= rows[at])
        fits = f"fits_{name}"
        return rows.mutate(**{fits: rows[fits] & ordered.coalesce(False)})

    def _reached(self, measure: Measure) -> object:
        """Where each unit first reached a step: the first day its rows count, and the instant the
        chain knows of it. A first step by date knows none.
        """
        if id(measure) in self.reach:
            return self.reach[id(measure)]
        at = self.source(measure)
        name = next(name for name, one in self.measures.items() if same(one, measure))
        rows = self._ordered(name, measure, self._table_rows(at))
        rows = rows.filter(self._counting(name, measure, rows), _inside(measure, rows))
        known = rows["at"]
        if self.dated[at]:
            known = ibis.null(known.type()) if measure.follows is None else rows[f"rat_{name}"]
        rows = rows.mutate(known=known)
        made = rows.group_by("unit").aggregate(day=rows.day.min(), at=rows.known.min())
        self.reach[id(measure)] = made = self.query.step(f"reached_{name}", made)
        return made

    def tables(self, measure: Measure) -> tuple[int, ...]:
        """The tables of a measure and of the steps it follows, each once."""
        return tuple(dict.fromkeys(self.source(one) for one in (measure, *earlier(measure))))

    def edge(self, measure: Measure, held: object) -> object:
        """The last day a measure's chain is over: over in each of its tables, so the least of their
        edges. A table that has no edge yet holds the chain back: its edge is null.
        """
        edges = [held[f"edge_{at}"] for at in self.tables(measure)]
        if isinstance(held, Mapping):
            return None if None in edges else min(edges)
        if len(edges) == 1:
            return edges[0]
        unknown = reduce(or_, [edge.isnull() for edge in edges])
        return ibis.ifelse(unknown, ibis.null("date"), ibis.least(*edges))

    def _before(self, at: int, rows: object, day: object) -> object:
        """Whether rows of a table came before their unit's exposure; by date, on an earlier day."""
        if self._by_date(at):
            return day < rows.exposed_day
        return rows["at"] < rows.exposed

    def _by_date(self, at: int) -> bool:
        """Whether a table and the exposures can be compared by date alone: either gives no hour."""
        return self.dated[at] or self.dated_log

    def _first_of_value(self, rows: object, names: Iterable[str]) -> dict[str, object]:
        """For each measure of different values, whether a row is the first of its unit's window
        with its value: such rows add up over days, as the numbers of values by day do not.
        """
        found = {}
        for name in names:
            one, value = self.measures[name], rows[f"value_{name}"]
            counts = _inside(one, rows) & self._counting(name, one, rows)
            parts = [rows.unit, self.query.key(value), counts]
            same = ibis.window(group_by=parts, order_by=rows.since)
            found[f"new_{name}"] = counts & (ibis.row_number().over(same) == 0)
        return found

    def _summed(self, name: str, measure: Measure, value: object, fits: object) -> dict:
        """What a measure needs of a day's values."""
        if measure.kind == "min":
            return {f"low_{name}": value.min(where=fits)}
        if measure.kind == "max":
            return {f"high_{name}": value.max(where=fits)}
        return {f"sum_{name}": self._sum_of(value, fits)}

    def _sum_of(self, values: object, where: object) -> object:
        """A unit's sum: in the order of its values where a row per unit is fetched, so that a later
        look reads the same bits (§3.5). Elsewhere the SQL stays as it was.
        """
        add = self.query.unit_total if self.fetched else self.query.total
        return add(values, where)

    def _units(self) -> object:
        """Every enrolled unit with its values over whole windows (§2.4)."""
        units, step = self.enrolled, self.query.step
        for at, days in enumerate(self.days):
            if days is not None:
                totals = days.group_by("unit").aggregate(**self._totals(days))
                units = _joined(units, step(f"totals_{at}", totals))
        for name, one in self.measures.items():
            if self.uptake and name == self.uptake[0]:
                units = _joined(units, self._took_up(name, one))
            elif one.kind == "latest":
                units = _joined(units, self._latest(name, one))
        units = step("joined", units)
        columns = {}
        for name in self.names:
            value, counts = f"value_{name}", units.counted
            if name == DAY:
                found = units.exposed_day
            elif name in self.windows:
                found, counts = self._value(name, units)
            elif self.uptake and name == self.uptake[0] and name in self.measures:
                at, within = self.source(self.measures[name]), self.uptake[1]
                left = units[f"edge_{at}"].delta(units.exposed_day, unit="day")
                # 24-hour days end during date E + within; whole dates are over a date sooner.
                last = 0 if within is None else within - self._by_date(at)
                counts &= (left >= last).coalesce(False)
                found = ibis.ifelse(counts, units[value].coalesce(0.0), _NONE)
            else:
                found = without_nan(units[value])
            columns |= {value: found, f"in_{name}": counts}
        for name in self.windows:
            if name not in self.names:  # a step that another step reads: its window, not its value
                columns[f"in_{name}"] = self._value(name, units)[1]
        columns["settled"] = reduce(
            and_, [columns[f"in_{name}"] for name in self.names], units.counted
        )
        if self.uptake:  # a unit whose time to take up is not over is in no estimate
            known = columns[f"in_{self.uptake[0]}"]
            columns |= {at: on & known for at, on in columns.items() if at.startswith("in_")}
        kept = ["unit", "arm", "exposed", "exposed_day", "start_day", "counted", "horizon"]
        kept += [] if self.cluster is None else ["cluster", "labels"]
        kept += [name for name in units.columns if name.startswith(("edge_", "gaps_", "skipped_"))]
        columns |= {f"events_{name}": units[f"rows_{name}"].coalesce(0) for name in self.windows}
        if self.uptake:  # a column of the log says it at exposure
            told = "taken_day" in units.columns
            took = as_float(columns[f"value_{self.uptake[0]}"]) == 1.0
            day = (
                units.taken_day if told else ibis.ifelse(took, units.exposed_day, ibis.null("date"))
            )
            columns["taken_day"] = day
        return step("units", units.select(*kept, **columns))

    def through(self, units: object, names: Sequence[str], offsets: Sequence[int]) -> object:
        """`units` with what its rows of days add up to by each week's end, `offsets[w - 1]` days
        after the first unit's entry, for `state`; and `events`, whether the unit has such rows.
        `begun` counts the days from that entry to the unit's start.
        """
        step, found, seen = self.query.step, units, [ibis.literal(False)]
        for at, days in enumerate(self.days):
            mine = [name for name in names if self.source(self.windows[name]) == at]
            if not mine:
                continue
            rows = days.join(units.select("unit", "begun"), "unit")
            totals = {f"seen_{at}": rows.count()}
            for w, offset in enumerate(offsets, 1):
                held = self._totals(rows, mine, rows.since + rows.begun <= offset)
                totals |= {f"{column}_{w}": total for column, total in held.items()}
            totals = rows.group_by("unit").aggregate(**totals)
            found = _joined(found, step(f"through_{at}", totals))
            seen.append(found[f"seen_{at}"].notnull())
        return step("through", found.mutate(events=reduce(or_, seen)))

    def state(self, units: object, names: Sequence[str], left: object, w: int) -> dict:
        """Each measure of `names` `left` days after the unit's start, of its rows through week w:
        `value_<name>`, `in_<name>` for whether its window is over; and `counted`, whether it began.
        """
        found = {"counted": units.counted & (left >= 0).fill_null(False)}
        for name in names:
            value, over = self._value(name, units, left=left, held=f"{name}_{w}")
            found |= {f"value_{name}": value, f"in_{name}": over}
        return found

    def _totals(
        self, days: object, names: Iterable[str] | None = None, by_then: object = None
    ) -> dict[str, object]:
        """What the days inside each measure's window add up to; `by_then` picks among them."""
        found = {}
        for name in self.windows if names is None else names:
            one = self.windows[name]
            inside = _inside(one, days)
            if by_then is not None:
                inside &= by_then
            for state, add in (*STATES.items(), ("gaps", "sum"), ("skipped", "sum")):
                if f"{state}_{name}" not in days.columns:
                    continue
                held = days[f"{state}_{name}"]
                if state == "sum" and one.kind != "distinct":
                    total = self._sum_of(held, inside)
                else:
                    total = getattr(held, add)(where=inside)
                found[f"{state}_{name}"] = total
        return found

    def _value(
        self, name: str, units: object, *, left: object = None, held: str | None = None
    ) -> tuple[object, object]:
        """A measure from what its rows add up to, null while its window is not over for the unit;
        and whether it is over. `left`, the days from the unit's start to an end it has reached,
        takes the place of those to the last day its table is complete, and `held` that of `name` in
        the columns of what the rows add up to.
        """
        measure = self.measures[name]
        if is_outcome(measure):
            if left is None:
                left = self.edge(measure, units).delta(units.start_day, unit="day")
            days = _days_read(measure, left + 1)
            over = units.counted & (left >= measure.last).coalesce(False)
        else:
            days, over = ibis.literal(measure.pre_days), units.counted
        return ibis.ifelse(over, value_of(held or name, measure, units, days), _NONE), over

    def _latest(self, name: str, measure: Measure) -> object:
        """Each unit's latest value of a column, before its exposure or ever (§2.5)."""
        rows = self._rows(f"of_{name}", measure)
        if measure.pre_days is not None:
            rows = rows.join(self.enrolled.select("unit", "exposed", "exposed_day"), "unit")
            day = local_day(rows["at"], self.said.offset)
            rows = rows.filter(self._before(self.source(measure), rows, day))
        rows = self.query.step(f"{name}_past", rows.select("unit", "at", "value"))
        last = rows.group_by("unit").aggregate(at=rows["at"].max())
        rows = rows.join(last, ["unit", "at"])
        values = rows.group_by("unit").aggregate(**{f"value_{name}": rows.value.max()})
        return self.query.step(f"{name}_latest", values)

    def _took_up(self, name: str, measure: Measure) -> object:
        """The units that took up an encouragement: at or after exposure, in whole days of 24 hours
        (§2.7).
        """
        rows, at, days = self._rows(f"of_{name}", measure), self.source(measure), self.uptake[1]
        of = self.enrolled.select("unit", "exposed", "exposed_day", edge=f"edge_{at}")
        rows = rows.join(of, "unit")
        day = local_day(rows["at"], self.said.offset)
        within = [~self._before(at, rows, day), day <= rows.edge]
        if days is not None:
            timed = rows["at"] < rows.exposed + ibis.interval(hours=24 * days)
            by_date = day.delta(rows.exposed_day, unit="day") < days
            within.append(by_date if self._by_date(at) else timed)
        took = rows.filter(*within).group_by("unit").aggregate(taken=rows["at"].min())
        found = {f"value_{name}": 1.0, "taken_day": local_day(took.taken, self.said.offset)}
        return self.query.step(f"{name}_taken", took.select("unit", **found))

    # By day

    def by_day(self, trend: str) -> object:
        """A row per unit and day from its start on, with the columns of `table`: values as of that
        day, or of that day alone (§2.8). `date` is the day. A unit that starts after the last day
        has one row, which counts for nothing.
        """
        units, step = self.table, self.query.step
        span = ibis.greatest(units.horizon.delta(units.start_day, unit="day") + 1, 1).coalesce(1)
        dense = units.filter(units.counted).mutate(since=ibis.range(0, span).unnest())
        day = dense.start_day + dense.since.as_interval("D")
        # DuckDB makes a timestamp of a date and an interval, and Ibis drops a plain cast to a date.
        found = step(f"{trend}_dates", dense.mutate(date=day.cast("timestamp").cast("date")))
        for at, days in enumerate(self.days):
            if days is not None and any(name.startswith("rows_") for name in days.columns):
                mine = [name for name in days.columns if name.split("_")[0] in (*STATES, "each")]
                right = days.filter(days.after).select("unit", "since", *mine)
                found = found.left_join(right, ["unit", "since"], rname="{name}_right")
                found = found.drop("unit_right", "since_right")
                found = step(f"{trend}_events_{at}", found)
        outcomes = {name: one for name, one in self.windows.items() if is_outcome(one)}
        so_far = ibis.cumulative_window(group_by=found.unit, order_by=found.since)
        held = {}
        for name, one in outcomes.items():
            held |= _as_of(name, one, found, None if trend == "daily" else so_far)
        found = step(f"{trend}_so_far", found.mutate(**held))
        columns, takers = self._takers(found, trend)
        for name, one in outcomes.items():
            edge = self.edge(one, found)
            known = takers & (found.date <= edge).coalesce(False)
            days, counts = ibis.literal(1), _within(one, found.since)
            if trend != "daily":
                days = _days_read(one, found.since + 1)
                counts = found.since >= one.first
            if trend == "completed":
                over = found[f"in_{name}"]
                counts = over if one.after is None else over & (found.since >= one.after)
            value = ibis.ifelse(known & counts, value_of(name, one, found, days), _NONE)
            columns |= {f"value_{name}": value, f"in_{name}": known & counts}
        return step(trend, found.mutate(**columns).select(*units.columns, "date"))

    def _takers(self, days: object, trend: str) -> tuple[dict, object]:
        """Who took up by each day, daily too; and the days that count, on which with "completed"
        the time to take up is over as well.
        """
        if not self.uptake:
            return {}, ibis.literal(True)
        name, within = self.uptake
        edge = days.horizon  # of a column of the log, which says it at exposure
        if name in self.measures:
            edge = days[f"edge_{self.source(self.measures[name])}"]
        shown = (days.date <= edge).coalesce(False)
        if trend == "completed" and within is not None:
            shown = shown & (days.date.delta(days.exposed_day, unit="day") >= within)
        took = as_float((days.taken_day <= days.date).coalesce(False))
        return {f"value_{name}": took, f"in_{name}": shown}, shown


_NONE = ibis.null("float64")


def _days_later(day: object, days: int) -> object:
    """A date some days later. DuckDB makes a timestamp of the two, and Ibis drops a plain cast."""
    return (day + ibis.interval(days=days)).cast("timestamp").cast("date")


def without_nan(value: object) -> object:
    """A column with null for NaN, which is no value; not every warehouse holds NaN equal to NaN. One
    of nothing but nulls may have no type, and is one of numbers.
    """
    if value.type().is_null():
        return value.cast("float64")
    if not value.type().is_floating():
        return value
    return ibis.ifelse(value.isnan(), ibis.null(value.type()), value)


def as_float(value: object) -> object:
    """A number or a truth value as a float."""
    return (value.cast("int32") if value.type().is_boolean() else value).cast("float64")


def is_outcome(measure: Measure) -> bool:
    """Whether a measure reads what happened after the start."""
    return measure.kind != "latest" and measure.pre_days is None


def value_of(name: str, measure: Measure, table: object, days: object) -> object:
    """A measure's value from what its rows add up to, over a number of days (§2.4)."""
    rows = table[f"rows_{name}"].coalesce(0)
    if measure.kind == "count":
        value = rows
    elif measure.kind == "occurred":
        value = (rows > 0).cast("int32")
    elif measure.kind in ("min", "max"):
        value = table[f"{'low' if measure.kind == 'min' else 'high'}_{name}"].coalesce(0.0)
    else:
        value = table[f"sum_{name}"].coalesce(0)  # of different values, how many are new
    if measure.kind == "average":
        value = value / rows.nullif(0)
    elif measure.kind == "daily_average":
        value = value / days.nullif(0)
    value = value.cast("float64")
    return ibis.ifelse(rows > 0, value, _NONE) if measure.no_rows == "missing" else value


def _as_of(name: str, measure: Measure, days: object, window: object) -> dict[str, object]:
    """What a unit's rows in its window add up to on a day: on that day, or with a `window` over
    days on all so far.
    """
    inside, found = _within(measure, days.since), {}
    for state, add in STATES.items():
        column = f"{state}_{name}"
        if column not in days.columns:
            continue
        # On a day alone, its own different values, new or not.
        held = f"each_{name}" if window is None and f"each_{name}" in days.columns else column
        value = ibis.ifelse(inside, days[held], ibis.null(days[held].type()))
        if window is not None:
            value = getattr(value, add)().over(window)
        found[column] = value
    return found


def _counts(measure: Measure, table: object) -> object:
    """Whether a row counts for a measure, whatever its unit and time: one with a null in the
    measure's column does not, unless it is read as zero or is a trait.
    """
    fits = _fits(measure, table)
    if measure.column is None or measure.missing == "zero" or measure.kind == "latest":
        return fits
    return fits & without_nan(table[measure.column]).notnull()


def _fits(measure: Measure, table: object) -> object:
    if measure.where is None:
        return ibis.literal(True)
    return table.bind(measure.where)[0].coalesce(False)


def _days_read(measure: Measure, end: object) -> object:
    """How many days of its window a measure has read when `end` days since the start are seen."""
    end = end if measure.after is None else ibis.least(end, measure.after)
    return end if measure.first == 0 else end - measure.first


def _within(measure: Measure, since: object) -> object:
    """Whether a day after the start is in a measure's window."""
    inside = since >= measure.first
    return inside if measure.after is None else inside & (since < measure.after)


def _inside(measure: Measure, rows: object) -> object:
    """Whether rows, or a day's part of them, are in a measure's window."""
    if is_outcome(measure):
        return rows.after & _within(measure, rows.since)
    return ~rows.after & (rows.since >= -measure.pre_days)


def _joined(units: object, values: object) -> object:
    """The units, each with its values if it has any."""
    return units.left_join(values, "unit", rname="{name}_right").drop("unit_right")


def refuse_conflicting(said: Exposures, fact: Mapping[str, object]) -> None:
    """Refuse units whose rows name two arms or none, counted in `fact`, unless they are left out."""
    if said.conflicting == "refuse" and (fact["mixed"] or fact["unassigned"]):
        details = {name: int(fact[name] or 0) for name in ("mixed", "unassigned")}
        code = "varying_unit" if fact["mixed"] else "missing_values"
        route = "conflicting='skip' or exposures with one arm for every unit"
        reason = "units have rows of two arms" if fact["mixed"] else "units have no arm"
        refuse(code, field="arm", value=said.arm, route=route, reason=reason, details=details)


def _check_uptake(name: str, measure: Measure) -> None:
    """Refuse a measure that does not say when a unit first took up, or that has days of its own."""
    if plain_occurred(measure):
        return
    route = "incr.measure.occurred(<events>, where=...) without days=, band=, pre_days= and after="
    reason = "it is taken up at an event, within uptake_days= of the design"
    details = {"kind": measure.kind}
    refuse(
        "invalid_option", field="uptake", value=name, route=route, reason=reason, details=details
    )


def refuse_gaps(measure: Measure, name: str, rows: int) -> None:
    """Refuse a measure some of whose events have a null that no rule explains."""
    if rows:
        words = ("zero", "skip")
        if measure.kind == "distinct" and not counts_from_zero(measure.events, measure.column):
            words = ("skip",)
        route = " or ".join(f"incr.measure.{measure.kind}(..., missing={one!r})" for one in words)
        details = {"column": measure.column, "rows": rows}
        refuse("missing_values", field="measures", value=name, route=route, details=details)


def refuse_relabelled(cluster: str, units: int) -> None:
    """Refuse units whose rows name two clusters."""
    if units:
        route = f"exposures with one {cluster!r} for every unit"
        details = {"units": units}
        refuse("varying_unit", field="cluster", value=cluster, route=route, details=details)


def unit_table(said: Exposures, spec: Spec | None, keep: Iterable[str]) -> object:
    """The table behind `Exposures.units`, its columns under the user's names."""
    cluster = uptake = None
    names = [*said.measures, *keep]
    if spec is not None:
        needs = needs_of(said, spec).values()
        cluster, uptake = (getattr(spec.design, name, None) for name in ("cluster", "uptake"))
        names = [name for metric in spec.metrics or () for name in metric.columns]
        names += [name for need in needs for name in need.columns if name not in (UPTAKE, TAKEN)]
        names += [*split_by(None, spec), *filter(None, [uptake]), *keep]
    names = [name for name in names if name not in (DAY, cluster)]
    within = getattr(spec.design, "uptake_days", None) if uptake else None
    took = uptake and (uptake, within)
    found = UnitSteps(said, names, cluster=cluster, uptake=took, fetched=True)
    units = found.table.filter(found.table.counted)
    _check_copy(found, units)
    if uptake:  # a copy says 0 or 1 of every unit
        units = units.filter(units[f"in_{uptake}"])
    made = {said.unit: units.unit, said.arm: units.arm}
    made |= {said.exposed: units.exposed_day if found.dated_log else units.exposed}
    made |= {DAY: units.exposed_day}
    made |= {TAKEN_DAY: units.taken_day} if uptake else {}
    made |= {cluster: units.cluster} if cluster else {}
    made |= {name: units[f"value_{name}"] for name in found.names}
    found.query.step("result", units.select(**made))
    return found.query.table()


def _check_copy(found: UnitSteps, units: object) -> None:
    """Refuse what `incr.analyze` would and the rows alone no longer show."""
    said, seen = found.said, found.seen
    gaps = [name for name in found.measures if f"gaps_{name}" in units.columns]
    checked = gaps or found.promises or found.cluster is not None or said.conflicting == "refuse"
    if not checked:
        return
    fact = seen.aggregate(mixed=seen.mixed.sum(), unassigned=seen.unassigned.sum())
    sums = {name: units[f"gaps_{name}"].sum() for name in gaps}
    if found.cluster is not None:
        sums["incr_relabelled"] = units.count(where=units.labels > 1)
    fact = fact.cross_join(units.aggregate(**sums)) if sums else fact
    fact = found.query.look(found.with_promises(fact))
    refuse_conflicting(said, fact)
    refuse_relabelled(found.cluster, fact.get("incr_relabelled") or 0)
    found.check_promises(fact)
    for name in gaps:
        refuse_gaps(said.measures[name], name, int(fact[name] or 0))
