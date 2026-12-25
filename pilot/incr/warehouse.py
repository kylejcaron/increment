"""Warehouse tables through Ibis: an experiment's per-unit table, and moments reduced in one query."""

import datetime
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass
from functools import partial
from functools import reduce as fold
from numbers import Integral, Real
from operator import and_

from narwhals.dependencies import is_ibis_table

from incr.errors import InvalidArgument, InvalidData, OutOfRange, Unsupported
from incr.frame import (
    Summary,
    _check_arguments,
    _check_arms,
    _check_binary,
    _check_column,
    _check_metrics,
    _check_missing,
    _check_numeric,
    _check_repeats,
    _rank,
)
from incr.moments import Moments

EPOCH = datetime.datetime(1970, 1, 1)


def _invalid(field: str, value: object, allowed: str, route: str, reason: str) -> InvalidArgument:
    """The refusal of an option that cannot be used as given."""
    return InvalidArgument(
        "invalid_option", field=field, value=value, allowed=allowed, route=route, reason=reason
    )


def _check_table(field: str, table: object, time: str, call: str) -> None:
    """Refuse a table that is not an Ibis table whose time column is a timestamp."""
    if not is_ibis_table(table):
        raise Unsupported(
            "unsupported",
            field=field,
            value=type(table).__name__,
            allowed="an Ibis table expression",
            route=f"{call} with {field} from an Ibis connection, such as con.table('<name>')",
            reason="rows are read where they are stored, through Ibis",
        )
    _check_column("time", time, table.columns, call)
    if not table[time].type().is_timestamp():
        raise _invalid(
            "time",
            time,
            "a timestamp column",
            f"{call} after casting {time!r} to a timestamp in the {field} expression",
            f"{time!r} holds {table[time].type()}, and each row needs an instant",
        )


@dataclass(frozen=True, slots=True)
class _Measure:
    """One value per unit, read from an events table over a window around the unit's exposure."""

    kind: str
    events: object
    column: str | None
    time: str
    days: int | None
    pre_days: int | None


def _measure(
    kind: str, events: object, column: str | None, time: str, days: object, pre_days: object
) -> _Measure:
    """A measure, refused unless its table, columns and window can be read."""
    call = f"incr.{kind}(...)"
    _check_table("events", events, time, call)
    given = [(field, n) for field, n in (("days", days), ("pre_days", pre_days)) if n is not None]
    wrong = [
        (field, n)
        for field, n in given
        if isinstance(n, bool) or not (isinstance(n, Integral) and 1 <= n < 2**31)
    ]
    if wrong or len(given) > 1:
        raise _invalid(
            *(wrong or given)[-1],
            "a whole number of days, from 1 to 2**31 - 1, for one of days and pre_days",
            f"{call} with days=<N> after exposure, pre_days=<N> before it, or neither",
            "a measure reads one window of whole local days",
        )
    if kind == "total":
        _check_column("column", column, events.columns, call)
        if not events[column].type().is_numeric():
            raise InvalidData(
                "not_numeric",
                field=column,
                value=str(events[column].type()),
                allowed="a numeric column",
                route=f"{call} after casting {column!r} to a number in the events expression",
                reason="a total is a sum of numbers",
            )
    return _Measure(kind, events, column, time, days, pre_days)


def total(
    events: object, column: str, *, time: str, days: int | None = None, pre_days: int | None = None
) -> _Measure:
    """Each unit's sum of a value column over its window."""
    return _measure("total", events, column, time, days, pre_days)


def count(
    events: object, *, time: str, days: int | None = None, pre_days: int | None = None
) -> _Measure:
    """Each unit's number of rows in its window."""
    return _measure("count", events, None, time, days, pre_days)


def occurred(
    events: object, *, time: str, days: int | None = None, pre_days: int | None = None
) -> _Measure:
    """1 for a unit with a row in its window, else 0."""
    return _measure("occurred", events, None, time, days, pre_days)


def _day(field: str, value: object) -> datetime.date:
    """A local day given as a date or as "YYYY-MM-DD"."""
    plain = isinstance(value, datetime.date) and not isinstance(value, datetime.datetime)
    try:
        day = value if plain else datetime.date.fromisoformat(value)
    except (TypeError, ValueError):
        day = None
    if day is None or not plain and str(day) != value:
        raise _invalid(
            field,
            value,
            'a datetime.date or "YYYY-MM-DD"',
            f"incr.Experiment(..., {field}='2025-01-15')",
            "the experiment's days are local calendar days, not instants",
        )
    return day


def _instant(column: object) -> object:
    """A timestamp column as UTC without a time zone; one without a zone already is."""
    import ibis

    if column.type().timezone is None:
        return column
    # Microseconds elapsed since the epoch; a cast or a difference of timestamps would be taken
    # in the session time zone.
    epoch = ibis.literal(EPOCH.replace(tzinfo=datetime.UTC))
    return ibis.literal(EPOCH) + column.delta(epoch, unit="microsecond").as_interval("us")


def _connections(table: object) -> set[int]:
    """The connections a table reads from, by identity: none for a memtable, one for unbound tables."""
    import ibis.expr.operations as ops

    stored = table.op().find((ops.DatabaseTable, ops.SQLQueryResult, ops.UnboundTable))
    return {id(getattr(node, "source", None)) for node in stored}


@dataclass(frozen=True, slots=True)
class Experiment:
    """An exposure log, the days it covers, and the measures to read for each enrolled unit."""

    exposures: object
    _: KW_ONLY
    unit: str
    arm: str
    time: str
    start: datetime.date | str
    observed_through: datetime.date | str
    measures: Mapping[str, _Measure]
    end: datetime.date | str | None = None
    utc_offset: float = 0

    def __post_init__(self) -> None:
        """Refuse a declaration that cannot be read, before any query."""
        call = "incr.Experiment(...)"
        _check_table("exposures", self.exposures, self.time, call)
        for field in ("unit", "arm"):
            _check_column(field, getattr(self, field), self.exposures.columns, call)
        taken = (self.unit, self.arm, "exposed_at", "exposure_day")
        clash = [field for field in ("arm", "unit") if taken.count(getattr(self, field)) > 1]
        if clash:
            raise _invalid(
                clash[0],
                getattr(self, clash[0]),
                "a column of its own, not named exposed_at or exposure_day",
                "incr.Experiment(exposures.rename(<new name>='<this column>'), ...)",
                "the units table holds the unit, the arm, exposed_at and exposure_day by name",
            )
        start, through = (_day(f, getattr(self, f)) for f in ("start", "observed_through"))
        for field, day in (("end", self.end), ("observed_through", through)):
            if day is not None and _day(field, day) < start:
                raise _invalid(
                    field,
                    day,
                    f"a day on or after start, {start}",
                    f"incr.Experiment(..., start=<a day no later than {field}>)",
                    "no exposure can fall inside the window",
                )
        offset, route = self.utc_offset, "incr.Experiment(..., utc_offset=<such as -5 or 5.5>)"
        number = isinstance(offset, Real) and not isinstance(offset, bool)
        if number and not -12 <= offset <= 14:
            raise OutOfRange(
                "out_of_range",
                field="utc_offset",
                value=offset,
                allowed="-12 <= utc_offset <= 14",
                route=route,
                reason="no local time is further from UTC",
            )
        if not number or offset * 4 % 1:
            raise _invalid(
                "utc_offset",
                offset,
                "a multiple of 0.25 hours between -12 and 14",
                route,
                "a local day starts a whole number of quarter hours from midnight UTC",
            )
        measures = self.measures if isinstance(self.measures, Mapping) else {}
        bad = [
            name
            for name, measure in measures.items()
            if not isinstance(name, str) or name in taken or not isinstance(measure, _Measure)
        ]
        if bad or not measures:
            raise _invalid(
                "measures",
                bad or self.measures,
                f"a non-empty mapping of names other than {', '.join(taken)} to measures",
                "incr.Experiment(..., measures={'<name>': incr.total(events, '<column>', time=...)})",
                "each measure is a column of the units table, built by total, count or occurred",
            )
        homes = _connections(self.exposures)
        for name, measure in measures.items():
            _check_column("unit", self.unit, measure.events.columns, f"incr.{measure.kind}(...)")
            try:
                self.exposures[self.unit] == measure.events[self.unit]  # noqa: B015
            except TypeError:  # Ibis refuses to compare columns of unlike types
                raise _invalid(
                    "measures",
                    name,
                    f"events whose {self.unit!r} has the type it has in exposures",
                    f"incr.{measure.kind}(...) after casting {self.unit!r} in the events expression",
                    f"{self.unit!r} cannot be compared between exposures and the events table",
                ) from None
            homes |= _connections(measure.events)
            if len(homes) > 1:
                raise _invalid(
                    "measures",
                    name,
                    "events tables of the connection that holds exposures and the other events",
                    f"incr.{measure.kind}(<a table of that one connection, or an ibis.memtable>, ...)",
                    "one query reads exposures and events, so one connection must hold them all",
                )

    def units(self, by: str | None = None) -> object:
        """A lazy Ibis table with one row per enrolled unit; a censored measure is null."""
        table, _ = _units(self, by, tuple(self.measures))
        named = [table.unit.name(self.unit), table.arm.name(self.arm)]
        named += [] if by is None else [table.by.name(by)]
        named += [table.exposed_at, table.exposure_day]
        return table.select(*named, *[table[f"m{i}"].name(m) for i, m in enumerate(self.measures)])


def _units(experiment: Experiment, by: str | None, names: tuple[str, ...]) -> tuple:
    """Enrolled units with measure i as m<i>, a total's unusable rows as bad<i>; and conflicts."""
    import ibis

    log, measures = experiment.exposures, experiment.measures
    taken = (experiment.unit, experiment.arm, "exposed_at", "exposure_day", *measures)
    if by is not None:
        _check_column("by", by, log.columns, "experiment.units(...)")
    if by in taken:
        raise _invalid(
            "by",
            by,
            f"a column of exposures not named {', '.join(taken)}",
            "rename the breakdown column in the exposures expression, or the measure",
            "the units table holds each of those in a column of its own name",
        )
    shift = ibis.interval(minutes=round(experiment.utc_offset * 60))
    start, through = (_day(f, getattr(experiment, f)) for f in ("start", "observed_through"))
    last = through if experiment.end is None else min(_day("end", experiment.end), through)
    picked = {"unit": log[experiment.unit], "arm": log[experiment.arm]}
    picked |= {"at": _instant(log[experiment.time])} | ({} if by is None else {"by": log[by]})
    log = log.select(**picked)
    log = log.filter(log.unit.notnull(), (log.at + shift).date().between(start, last))
    facts = {"arm": log.arm.min(), "exposed_at": log.at.min()}
    facts |= {"conflict": (log.arm.nunique() > 1) | log.arm.isnull().any()}
    units = log.group_by("unit").aggregate(**facts)
    if by is not None:
        earliest = units.select("unit", "exposed_at").join(log, ["unit", ("exposed_at", "at")])
        segment = earliest.group_by("unit").aggregate(by=earliest.by.min())
        units = units.left_join(segment, "unit").drop("unit_right")
    units = units.mutate(exposure_day=(units.exposed_at + shift).date())
    enrolled = table = units.filter(~units.conflict).drop("conflict")
    sources = {}
    for i, name in enumerate(names):
        sources.setdefault((measures[name].events, measures[name].time), []).append(i)
    for (events, time), members in sources.items():
        totals = {
            f"v{i}": events[measures[names[i]].column].cast("float64")
            for i in members
            if measures[names[i]].kind == "total"
        }
        rows = events.select(unit=events[experiment.unit], at=_instant(events[time]), **totals)
        rows = enrolled.join(rows.mutate(day=(rows.at + shift).date()), "unit")
        ahead, after = rows.day.delta(rows.exposure_day, unit="day"), rows.at > rows.exposed_at
        values = {}
        for i in members:
            measure = measures[names[i]]
            if measure.days is not None:
                counted = after & (ahead < measure.days)
            elif measure.pre_days is not None:
                counted = (rows.at < rows.exposed_at) & (ahead >= -measure.pre_days)
            else:
                counted = after & (rows.day <= through)
            values[f"m{i}"] = rows.count(where=counted)
            if measure.kind == "total":
                value = rows[f"v{i}"]
                values[f"m{i}"] = value.sum(where=counted)
                unusable = value.isnull() | value.isnan() | value.isinf()
                values[f"bad{i}"] = rows.count(where=counted & unusable)
        table = table.left_join(rows.group_by("unit").aggregate(**values), "unit").drop(
            "unit_right"
        )
    final = {}
    for i, name in enumerate(names):
        measure, value = measures[name], table[f"m{i}"].fill_null(0)
        value = value > 0 if measure.kind == "occurred" else value
        value = value.cast("float64" if measure.kind == "total" else "int64")
        if measure.days is not None:
            complete = (
                ibis.literal(through).delta(table.exposure_day, unit="day") >= measure.days - 1
            )
            value = ibis.cases((complete, value))
        final[f"m{i}"] = value
        if measure.kind == "total":
            final[f"bad{i}"] = table[f"bad{i}"].fill_null(0)
    return table.mutate(**final), units.conflict.sum()


def _cells(flat: object, columns: list[str], metrics: tuple, scalars: dict) -> list[dict]:
    """Run the one query: per segment and arm, the units, unusable rows and each metric's sums."""
    from ibis.common.exceptions import IbisError

    span, keys = range(len(columns)), [key for key in ("by", "arm") if key in flat.columns]
    # Sums are taken about each column's mean in its own segment and arm: a pivot near the data.
    pivots = flat.group_by(keys).aggregate(**{f"p{i}": flat[f"v{i}"].mean() for i in span})
    flat = flat.left_join(pivots, keys).drop(*[f"{key}_right" for key in keys])
    sums = {"n": flat.count()} | {f"p{i}": flat[f"p{i}"].max() for i in span}
    sums |= {name: flat[name].sum() for name in flat.columns if name[0] == "g"}
    for m, metric in enumerate(metrics):
        places = [columns.index(column) for column in metric.columns]
        complete = fold(and_, [flat[f"v{i}"].notnull() for i in places])
        centred = [flat[f"v{i}"] - flat[f"p{i}"] for i in places]
        sums[f"n{m}"] = flat.count(where=complete)
        for j, deviation in enumerate(centred):
            sums[f"s{m}_{j}"] = deviation.sum(where=complete)
            for k, other in enumerate(centred[: j + 1]):
                sums[f"q{m}_{j}_{k}"] = (deviation * other).sum(where=complete)
        if metric.kind == "conversion":
            outcome = flat[f"v{places[0]}"]
            sums[f"w{m}"] = outcome.min(where=outcome.notin([0, 1]))
    query = flat.group_by(keys).aggregate(**sums)
    query = query.mutate(**{name: scalar.as_scalar() for name, scalar in scalars.items()})
    # Refused when Ibis cannot send the query; what the warehouse raises while running it is not.
    try:
        return query.to_pyarrow().to_pylist()
    except IbisError as error:
        raise Unsupported(
            "unsupported",
            field="data",
            value=type(error).__name__,
            allowed="tables of one connection, in a query that its warehouse can express",
            route="incr.summarize(...) on tables taken from one connection, such as con.table(...)",
            reason=str(error),
        ) from error


def reduce(
    data: object, metrics: object, arm: str | None, by: str | None, unit: str | None
) -> Summary:
    """Each metric's moments by segment and arm for an Ibis table or an Experiment, in one query."""
    experiment = data if isinstance(data, Experiment) else None
    if experiment is None:
        _check_arguments(data.columns, arm, metrics, by, unit)
    else:
        for field, value in (("arm", arm), ("unit", unit)):
            if value is not None:
                raise _invalid(
                    field,
                    value,
                    "None with an Experiment",
                    f"incr.summarize(experiment, metrics=...) without {field}",
                    f"the experiment declares its {field} column",
                )
        _check_metrics(metrics, by, experiment.arm)
    columns = list(dict.fromkeys(column for metric in metrics for column in metric.columns))
    span = range(len(columns))
    if experiment is None:
        for column in columns:
            _check_numeric(column, data[column].type())
        values = [data[column].cast("float64") for column in columns]
        picked = {f"g{i}": v.isnull() | v.isnan() | v.isinf() for i, v in enumerate(values)}
        picked |= {"arm": data[arm]} | ({} if unit is None else {"unit": data[unit]})
        picked |= {} if by is None else {"by": data[by]}
        scalars, remedy = {}, "dropping or filling"
    else:
        for column in columns:
            _check_column("metrics", column, experiment.measures)
        data, conflicting = _units(experiment, by, tuple(columns))
        arm, values = experiment.arm, [data[f"m{i}"].cast("float64") for i in span]
        picked = {f"g{i}": data[f"bad{i}"] for i in span if f"bad{i}" in data.columns}
        picked |= {"arm": data.arm} | ({} if by is None else {"by": data.by})
        scalars = {"conflicting": conflicting}
        remedy = "filling or filtering out, in the events or exposures expression,"
    flat = data.select(**picked, **{f"v{i}": value for i, value in enumerate(values)})
    if unit is not None:
        repeats = flat.count() - flat.unit.nunique() - flat.unit.isnull().any().cast("int64")
        scalars = {"repeats": repeats}
    cells = _cells(flat, columns, metrics, scalars)
    checks, labels = [], {}
    for key, name in (("arm", arm),) if by is None else (("by", by), ("arm", arm)):
        absent = sum(row["n"] for row in cells if row[key] is None or row[key] != row[key])
        checks.append(partial(_check_missing, name, absent, remedy))
        found = {row[key] for row in cells if row[key] == row[key]} - {None}
        labels[key] = tuple(sorted(found, key=_rank))
    arms, segments = labels["arm"], labels.get("by", (None,))
    # An experiment's first refusal is fewer than two enrolled arms; a table's null keys come first.
    checks.insert(len(checks) if experiment is None else 0, partial(_check_arms, arm, arms))
    for check in checks:
        check()
    for i, column in enumerate(columns):
        _check_missing(column, sum(row.get(f"g{i}", 0) for row in cells), remedy)
    for m, metric in enumerate(metrics):
        others = [row[f"w{m}"] for row in cells if row.get(f"w{m}") is not None]
        _check_binary(metric.columns[0], min(others, default=None))
    if unit is not None:
        _check_repeats(unit, cells[0]["repeats"])
    cells.sort(key=lambda row: (_rank(row.get("by")), _rank(row["arm"])))
    moments = {}
    for m, metric in enumerate(metrics):
        span = range(len(metric.columns))
        for row in cells:
            moments[metric.name, row.get("by"), row["arm"]] = Moments(
                row[f"n{m}"],
                tuple(row[f"p{columns.index(column)}"] or 0.0 for column in metric.columns),
                tuple(row[f"s{m}_{j}"] or 0.0 for j in span),
                tuple(
                    tuple(row[f"q{m}_{max(j, k)}_{min(j, k)}"] or 0.0 for k in span) for j in span
                ),
            )
    if experiment is None:
        return Summary(metrics, by, arms, segments, moments)
    enrolled = {(row.get("by"), row["arm"]): row["n"] for row in cells}
    return Summary(metrics, by, arms, segments, moments, None, enrolled, cells[0]["conflicting"])
