"""From a log of exposures and tables of events to one row per unit, or per unit and day.

Section numbers are those of pilot/features/warehouse_reader/method.md.
"""

from collections.abc import Iterable, Mapping
from datetime import date
from functools import reduce
from operator import and_, or_

import ibis

from incr.analysis import needs_of
from incr.cells import TAKEN, UPTAKE
from incr.errors import refuse
from incr.segments import split_by
from incr.spec import Spec
from incr.stored import TAKEN_DAY, connection
from incr.warehouse.exposures import DAY, LATEST, Exposures
from incr.warehouse.measure import Events, Measure
from incr.warehouse.statement import Statement, check_column, local_day

NEVER = date(1, 1, 1)
ANCHORS = ("exposed", "exposed_day", "start", "start_day", "horizon")
STATES = {"rows": "sum", "sum": "sum", "low": "min", "high": "max"}  # and how days add up


class Units:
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
    ) -> None:
        self.said, self.names = said, tuple(dict.fromkeys(names))
        self.cluster, self.uptake = cluster, uptake
        known = tuple(dict.fromkeys((*said.measures, *said.table.columns, DAY)))
        for name in self.names:
            if name not in known:
                route = "the name of a measure or of a column of the exposures"
                refuse("unknown_column", field="metrics", value=name, allowed=known, route=route)
        if cluster is not None:
            check_column("cluster", cluster, said.table)
        self.measures = {name: said.measures[name] for name in self.names if name in said.measures}
        took_up = uptake[0] if uptake else None
        # The measures that add up the rows of a window: after the unit's start, or before exposure.
        self.windows = {
            name: one
            for name, one in self.measures.items()
            if one.kind != "latest" and name != took_up
        }
        self.sources = self._sources()
        self.query = Statement(connection([said.table, *(one.table for one in self.sources)]))
        self.loaded = self._loaded()
        self.seen, self.enrolled = self._enrolled()
        self.days = [self._days(at) for at in range(len(self.sources))]
        self.table = self._units()

    # Which tables, and how far each is loaded

    def _sources(self) -> list[Events]:
        """The events tables behind the measures, each once."""
        found: dict[tuple, Events] = {}
        wanted = [*self.measures.values(), *filter(None, [self.said.trigger])]
        if self._open_ended:  # the last day is that of every measure declared (§2.3)
            wanted += self.said.measures.values()
        for measure in wanted:
            found.setdefault((measure.events.table.op(), measure.events.time), measure.events)
        return list(found.values())

    def source(self, measure: Measure) -> int:
        """The place of a measure's table in `sources`."""
        sought = measure.events.table.op(), measure.events.time
        return [(one.table.op(), one.time) for one in self.sources].index(sought)

    @property
    def _open_ended(self) -> bool:
        """Whether nothing but the events says when the observation ends."""
        return self.said.observed_through == LATEST and self.said.observation_end is None

    def _loaded(self) -> object:
        """One row: the last day that counts, and for each table the day of its last row and the day
        up to which a window on it can be judged (§2.3).
        """
        said, found = self.said, []
        outcomes = [one for one in said.measures.values() if is_outcome(one)]
        for at, events in enumerate(self.sources):
            day = local_day(self.query.instant(events.table[events.time]), said.offset)
            last = {f"last_{at}": day.max()}
            if self._open_ended:
                fits = [_counts(one, events.table) for one in outcomes if self.source(one) == at]
                last[f"seen_{at}"] = day.max(where=reduce(or_, fits, ibis.literal(False)))
            found.append(self.query.step(f"loaded_{at}", events.table.aggregate(**last)))
        found = found or [ibis.literal(0).name("no_events").as_table()]
        one = reduce(lambda left, right: left.cross_join(right), found)
        if self._open_ended:
            never = ibis.literal(NEVER)  # not every warehouse's GREATEST passes over a null
            seen = [one[f"seen_{at}"].coalesce(never) for at in range(len(self.sources))]
            horizon = (ibis.greatest(*seen) if seen else never).nullif(never)
        else:
            horizon = ibis.literal(said.observation_end or said.observed_through)
        judged = {f"edge_{at}": horizon for at in range(len(self.sources))}
        if said.observed_through == LATEST:
            judged = {
                f"edge_{at}": ibis.least(horizon, one[f"last_{at}"].coalesce(horizon))
                for at in range(len(self.sources))
            }
        return self.query.step("loaded", one.mutate(horizon=horizon, **judged))

    # Who is enrolled

    def _enrolled(self) -> tuple[object, object]:
        """The units seen in the enrolment window, and those of them in one arm, each with its first
        exposure and the instant its outcomes start (§2.1).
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
        day = local_day(log.exposed, said.offset)
        inside = [log.unit.notnull(), day >= ibis.literal(said.start)]
        inside += [] if said.end is None else [day <= ibis.literal(said.end)]
        log = step("exposures", log.filter(*inside))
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
        seen = step("seen", units.mutate(exposed_day=local_day(units.exposed, said.offset)))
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
        rows = self._rows("trigger", self.said.trigger)
        found = rows.join(units.select("unit", "exposed", "horizon"), "unit")
        day = local_day(found["at"], self.said.offset)
        found = found.filter(found["at"] >= found.exposed, day <= found.horizon)
        return self.query.step(
            "triggered", found.group_by("unit").aggregate(start=found["at"].min())
        )

    def _rows(self, name: str, measure: Measure) -> object:
        """The rows of events that one measure counts, whatever their time."""
        table, events = measure.events.table, measure.events
        value = {} if measure.column is None else {"value": table[measure.column]}
        at = self.query.instant(table[events.time])
        rows = table.filter(_counts(measure, table)).select(
            unit=table[self.said.unit], at=at, **value
        )
        return self.query.step(
            f"{name}_rows", rows.filter(rows.unit.notnull(), rows["at"].notnull())
        )

    # Their values

    def _days(self, at: int) -> object | None:
        """What a table holds by unit and day, for the measures that add up its rows: how many rows,
        and their sum or extreme.

        `since` counts days from the start, and before exposure from the exposure day, which has rows
        on both sides; `after` tells them apart.
        """
        measures = {name: one for name, one in self.windows.items() if self.source(one) == at}
        if not measures:
            return None
        events, step = self.sources[at], self.query.step
        table, columns = events.table, {}
        for name, one in measures.items():
            columns[f"fits_{name}"] = _fits(one, table)
            if one.column is not None:
                value = table[one.column]
                columns[f"null_{name}"] = value.isnull()
                if one.kind not in ("count", "occurred"):
                    value = value.cast("int8") if value.type().is_boolean() else value
                    columns[f"value_{name}"] = value.cast("float64")
        at_ = self.query.instant(table[events.time])
        rows = step(f"events_{at}", table.select(unit=table[self.said.unit], at=at_, **columns))
        rows = rows.join(self.enrolled.select("unit", *ANCHORS), "unit")
        rows = rows.mutate(day=local_day(rows["at"], self.said.offset))
        rows = rows.filter(
            (rows["at"] < rows.exposed) | ((rows["at"] > rows.start) & (rows.day <= rows.horizon))
        )
        after = rows["at"] > rows.start
        since = ibis.ifelse(
            after,
            rows.day.delta(rows.start_day, unit="day"),
            rows.day.delta(rows.exposed_day, unit="day"),
        )
        rows = step(f"dated_{at}", rows.select("unit", *columns, after=after, since=since))
        rows = rows.filter(reduce(or_, [_inside(one, rows) for one in measures.values()]))
        found = {}
        for name, one in measures.items():
            fits = rows[f"fits_{name}"]
            if one.column is not None:
                gone = rows[f"null_{name}"]
                if one.missing == "refuse":
                    found[f"gaps_{name}"] = rows.count(where=fits & gone)
                fits = fits if one.missing == "zero" else fits & ~gone
            found[f"rows_{name}"] = rows.count(where=fits)
            if f"value_{name}" in columns:
                value = rows[f"value_{name}"].coalesce(0.0)
                found |= self._summed(name, one, value, fits)
        by_day = rows.group_by("unit", "after", "since").aggregate(**found)
        return step(f"days_{at}", by_day)

    def _summed(self, name: str, measure: Measure, value: object, fits: object) -> dict:
        """What a measure needs of a day's values."""
        if measure.kind == "min":
            return {f"low_{name}": value.min(where=fits)}
        if measure.kind == "max":
            return {f"high_{name}": value.max(where=fits)}
        if measure.kind == "distinct" and not is_outcome(measure):  # different values, not totals
            return {f"sum_{name}": ibis.ifelse(fits, value, ibis.null("float64")).collect()}
        return {f"sum_{name}": self.query.total(value, fits)}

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
            elif self.uptake and name == self.uptake[0]:
                found = units[value].cast("float64").coalesce(0.0)
            else:
                found = units[value]
            columns |= {value: found, f"in_{name}": counts}
        columns["settled"] = reduce(
            and_, [columns[f"in_{name}"] for name in self.names], units.counted
        )
        if self.uptake and self.uptake[1] is not None:
            days = units.horizon.delta(units.exposed_day, unit="day") + 1
            columns["settled"] &= (days >= self.uptake[1]).coalesce(False)
        kept = ["unit", "arm", "exposed", "exposed_day", "start_day", "counted", "horizon"]
        kept += [] if self.cluster is None else ["cluster", "labels"]
        kept += [name for name in units.columns if name.startswith(("edge_", "gaps_"))]
        if self.uptake:  # a column of the log says it at exposure
            told = "taken_day" in units.columns
            took = columns[f"value_{self.uptake[0]}"].cast("float64") == 1.0
            day = (
                units.taken_day if told else ibis.ifelse(took, units.exposed_day, ibis.null("date"))
            )
            columns["taken_day"] = day
        return step("units", units.select(*kept, **columns))

    def _totals(self, days: object) -> dict[str, object]:
        """What the days inside each measure's window add up to."""
        found = {}
        for name, one in self.windows.items():
            inside = _inside(one, days)
            for state, add in (*STATES.items(), ("gaps", "sum")):
                if f"{state}_{name}" not in days.columns:
                    continue
                held = days[f"{state}_{name}"]
                if state == "sum" and one.kind != "distinct":
                    total = self.query.total(held, inside)
                elif state == "sum" and is_outcome(one):
                    total = held.nunique(where=inside & (days[f"rows_{name}"] > 0))
                elif state == "sum":
                    total = held.collect(where=inside).flatten().unique().length()
                else:
                    total = getattr(held, add)(where=inside)
                found[f"{state}_{name}"] = total
        return found

    def _value(self, name: str, units: object) -> tuple[object, object]:
        """A measure from what its rows add up to, null while its window is not over for the unit;
        and whether it is over.
        """
        measure = self.measures[name]
        if is_outcome(measure):
            days = units.horizon.delta(units.start_day, unit="day") + 1
            days = days if measure.after is None else ibis.least(days, measure.after)
            left = units[f"edge_{self.source(measure)}"].delta(units.start_day, unit="day")
            over = units.counted & (left >= measure.last).coalesce(False)
        else:
            days, over = ibis.literal(measure.pre_days), units.counted
        return ibis.ifelse(over, value_of(name, measure, units, days), _NONE), over

    def _latest(self, name: str, measure: Measure) -> object:
        """Each unit's latest value of a column, before its exposure or ever (§2.5)."""
        rows = self._rows(name, measure)
        if measure.pre_days is not None:
            rows = rows.join(self.enrolled.select("unit", "exposed"), "unit")
            rows = rows.filter(rows["at"] < rows.exposed)
        last = rows["at"].max().over(ibis.window(group_by=rows.unit))
        rows = self.query.step(f"{name}_last", rows.filter(rows["at"] == last))
        values = rows.group_by("unit").aggregate(**{f"value_{name}": rows.value.max()})
        return self.query.step(f"{name}_latest", values)

    def _took_up(self, name: str, measure: Measure) -> object:
        """The units that took up an encouragement: at or after exposure, in whole days of 24 hours
        (§2.7).
        """
        rows = self._rows(name, measure)
        rows = rows.join(self.enrolled.select("unit", "exposed", "horizon"), "unit")
        within, days = [rows["at"] >= rows.exposed], self.uptake[1]
        if days is not None:
            within.append(rows["at"] < rows.exposed + ibis.interval(hours=24 * days))
        if self.said.observed_through != LATEST:
            within.append(local_day(rows["at"], self.said.offset) <= rows.horizon)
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
                mine = [name for name in days.columns if name.split("_")[0] in STATES]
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
        shown = (found.date <= found.horizon).coalesce(False)
        columns, known = self._takers(found, trend, shown)
        for name, one in outcomes.items():
            days, counts = ibis.literal(1), _within(one, found.since)
            if trend != "daily":
                end = found.since + 1
                days = (end if one.after is None else ibis.least(end, one.after)) - one.first
                counts = found.since >= one.first
            if trend == "completed":
                over = found[f"in_{name}"]
                counts = over if one.after is None else over & (found.since >= one.after)
            value = ibis.ifelse(known & counts, value_of(name, one, found, days), _NONE)
            columns |= {f"value_{name}": value, f"in_{name}": known & counts}
        return step(trend, found.mutate(**columns).select(*units.columns, "date"))

    def _takers(self, days: object, trend: str, shown: object) -> tuple[dict, object]:
        """Who took up by each day, daily too; and the days that count, on which with "completed"
        the time to take up is over as well.
        """
        if not self.uptake:
            return {}, shown
        name, within = self.uptake
        if trend == "completed" and within is not None:
            shown = shown & (days.date.delta(days.exposed_day, unit="day") >= within)
        took = (days.taken_day <= days.date).coalesce(False).cast("float64")
        return {f"value_{name}": took, f"in_{name}": shown}, shown


_NONE = ibis.null("float64")


def is_outcome(measure: Measure) -> bool:
    """Whether a measure reads what happened after the start."""
    return measure.kind != "latest" and measure.pre_days is None


def value_of(name: str, measure: Measure, table: object, days: object) -> object:
    """A measure's value from what its rows add up to, over a number of days (§2.4)."""
    rows = table[f"rows_{name}"].coalesce(0)
    if measure.kind == "count":
        value = rows
    elif measure.kind == "occurred":
        value = (rows > 0).cast("int8")
    elif measure.kind in ("min", "max"):
        value = table[f"{'low' if measure.kind == 'min' else 'high'}_{name}"].coalesce(0.0)
    else:
        value = table[f"sum_{name}"].coalesce(0)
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
        value = ibis.ifelse(inside, days[column], ibis.null(days[column].type()))
        if state == "sum" and measure.kind == "distinct":
            value = ibis.ifelse(days[f"rows_{name}"] > 0, value, _NONE)
            if window is None:
                value = value.notnull().cast("int64")
            else:
                value = value.collect().over(window).unique().length()
        elif window is not None:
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
    return fits & table[measure.column].notnull()


def _fits(measure: Measure, table: object) -> object:
    if measure.where is None:
        return ibis.literal(True)
    return table.bind(measure.where)[0].coalesce(False)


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


def refuse_gaps(measure: Measure, name: str, rows: int) -> None:
    """Refuse a measure some of whose events have a null that no rule explains."""
    if rows:
        route = f"incr.measure.{measure.kind}(..., missing='zero') or missing='skip'"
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
    found = Units(said, names, cluster=cluster, uptake=uptake and (uptake, within))
    units = found.table.filter(found.table.counted)
    _check_copy(found, units)
    made = {said.unit: units.unit, said.arm: units.arm, said.exposed: units.exposed}
    made |= {DAY: units.exposed_day}
    made |= {TAKEN_DAY: units.taken_day} if uptake else {}
    made |= {cluster: units.cluster} if cluster else {}
    made |= {name: units[f"value_{name}"] for name in found.names}
    found.query.step("result", units.select(**made))
    return found.query.table()


def _check_copy(found: Units, units: object) -> None:
    """Refuse what `incr.analyze` would and the rows alone no longer show."""
    said, seen = found.said, found.seen
    gaps = [name for name in found.measures if f"gaps_{name}" in units.columns]
    if not gaps and found.cluster is None and said.conflicting != "refuse":
        return
    fact = seen.aggregate(mixed=seen.mixed.sum(), unassigned=seen.unassigned.sum())
    sums = {name: units[f"gaps_{name}"].sum() for name in gaps}
    if found.cluster is not None:
        sums["incr_relabelled"] = units.count(where=units.labels > 1)
    fact = found.query.look(fact.cross_join(units.aggregate(**sums)) if sums else fact)
    refuse_conflicting(said, fact)
    refuse_relabelled(found.cluster, fact.get("incr_relabelled") or 0)
    for name in gaps:
        refuse_gaps(said.measures[name], name, int(fact[name] or 0))
