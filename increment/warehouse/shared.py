"""The `metric_definitions:` block: metrics kept in a file of their own, which other tools read too.

Each metric it takes becomes the entry that `metrics:` would hold. What that file says of its tables
is a promise, checked on their rows in the statement an analysis sends.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from types import ModuleType
from typing import NoReturn

import ibis

from increment.errors import refuse
from increment.metrics import band_days
from increment.warehouse.files import (
    JUDGED,
    WINDOW_WORDS,
    Faults,
    Faulty,
    Item,
    Record,
    days,
    faulty,
    filled,
    many,
    optional,
    pairs,
    read_file,
    shaped,
    text,
    within,
)

KEY = "metric_definitions"
OPTIONS = Record({"entity": text, "window_days": days(1)}, JUDGED, empty=("window_days",))
BLOCK = Record(
    {"file": filled, "use": many(text, 1)},
    {
        "sources": optional(pairs(text), {}),  # a source there -> a fact source here
        "measures": optional(pairs(text), {}),  # a sum or count there -> a fact here
        "metrics": optional(pairs(OPTIONS), {}),
    },
)
COMPARISONS = {"eq": "equals", "ne": "not_equals", "in": "in"}
COMPARISONS |= {"lt": "lt", "le": "lte", "gt": "gt", "ge": "gte"}
DTYPES = {"string": "string", "boolean": "bool", "integer": "int", "number": "float"}


@dataclass(frozen=True)
class Block:
    """The one block of a set of files, and the metrics of the file it names."""

    file: str
    held: Mapping[str, object]
    catalog: object  # an `increment_metrics.Catalog`
    others: frozenset[Path]  # the files that hold no definitions of ours


def find(files: Iterable[Path], path: str | PathLike) -> Block | None:
    """The block in the files at a path, if one of them has it."""
    read = {file: read_file(file) for file in files if KEY.encode() in file.read_bytes()}
    blocks = [file for file, held in read.items() if KEY in held]
    if not blocks:
        return None
    file = blocks[0]
    if len(blocks) > 1:
        faulty(str(blocks[1]), KEY, "another file declares it too")
    try:
        held = BLOCK(read[file][KEY])
    except Faulty as fault:
        faulty(str(file), within(KEY, fault), fault.reason)
    if len({*held["use"]}) < len(held["use"]):
        faulty(str(file), f"{KEY}.use", "it names a metric twice")
    root = Path(path) if Path(path).is_dir() else Path(path).parent
    given = (file.parent / held["file"]).resolve()
    if given == file.resolve():
        faulty(str(file), f"{KEY}.file", "it names this file itself")
    if Path(held["file"]).is_absolute():
        faulty(str(file), f"{KEY}.file", "it is no path relative to this file")
    _check_inside(file, f"{KEY}.file", given, root)
    package = _package(file)
    # What a metrics file imports; releases without this function import nothing.
    imported_files = getattr(package, "imported_files", lambda _: ())
    try:
        imported = imported_files(given)
        for other in imported:
            _check_inside(given, "import", other, root)
        catalog = package.load(given)
    except package.CatalogError as fault:
        faulty(str(fault.path), f"line {fault.line}", fault.detail)
    except OSError as fault:
        faulty(str(file), f"{KEY}.file", f"it cannot be read: {fault.strerror}")
    return Block(str(file), held, catalog, frozenset({given, *imported}))


def _check_inside(file: Path, place: str, named: Path, root: Path) -> None:
    if not named.is_relative_to(root.resolve()):
        reason = f"it names {named.name!r}, outside the directory of the definitions"
        faulty(str(file), place, reason)


def _package(file: Path) -> ModuleType:
    """The package of the format, which only a file with the block needs."""
    try:
        import increment_metrics
    except ModuleNotFoundError as absent:
        if absent.name != "increment_metrics":
            raise
        route = 'pip install "increment[metric-definitions]"'
        reason = "it needs the package 'increment-metrics', which is not installed"
        details = {"file": str(file)}
        refuse("unsupported", field="path", value=KEY, route=route, reason=reason, details=details)
    return increment_metrics


# From a metric there to an entry of `metrics:`


@dataclass(frozen=True, slots=True)
class Promised:
    """What the shared file says of the tables behind one metric."""

    keys: tuple[tuple[str, str], ...]  # a fact, and the column that names each of its rows once
    roster: tuple[str, str] | None = None  # the table of all units that count, and their column


def entries(block: Block, sources: Iterable[dict], faults: Faults) -> list[dict[str, object]]:
    """The metrics a block takes, as `metrics:` would hold them; `promised` is what is to check."""
    found, by_name = [], {source["name"]: source for source in sources}
    for name in block.held["use"]:
        one = _Translation(block, by_name, name)
        try:
            values, promised = one.entry()
        except Faulty as fault:
            faults.add(block.file, within(one.place, fault), fault.reason)
            continue
        item = Item("metrics", values, block.file, 0, own=one.place)
        found += [{**entry, "promised": promised} for entry in shaped([item], faults)]
    return found


class _Translation:
    """One metric of the shared file in the words of ours."""

    def __init__(self, block: Block, sources: Mapping[str, dict], name: str) -> None:
        self.block, self.sources, self.name = block, sources, name
        self.held, self.catalog = block.held, block.catalog
        self.place = f"{KEY}.metrics.{name}"

    def entry(self) -> tuple[dict[str, object], Promised]:
        metric, options = self.catalog.metrics.get(self.name), self.held["metrics"].get(self.name)
        if metric is None:
            raise Faulty(f"{self.held['file']!r} declares no metric of this name")
        formula = getattr(metric, "formula", None)
        names = () if formula is None else self._sides(formula)
        if options is None:
            raise Faulty("it is missing, and says the entity and the window_days")
        if isinstance(options["window_days"], tuple):
            if hasattr(metric, "conversion"):
                self._conversion_window(options["window_days"])
            route = (
                "the metric under metrics:, with window_days: [<first day>, <first day left out>]"
            )
            reason = "the shared format has no window that starts after the day of entry"
            self._unsupported(reason, route)
        judged = {one: options[one] for one in options["given"] if one in JUDGED}
        if names:
            (top, unit, key), (bottom, other, second) = (
                self._measured(one, options) for one in names
            )
            if unit != other:
                raise Faulty(f"its two parts are per {unit!r} and per {other!r}")
            values = {"type": "ratio", "numerator": top, "denominator": bottom}
            promised = Promised(tuple(dict.fromkeys([key, second])))
        else:
            kind = "conversion" if hasattr(metric, "conversion") else "mean"
            rule = metric.conversion if kind == "conversion" else metric.per_unit_mean
            measure = rule.event_count if kind == "conversion" else rule.measure
            part, unit, key = self._measured(measure, options)
            if kind == "conversion":
                del part["aggregation"]
            values = {"type": kind, **part}
            promised = Promised((key,), self._roster(rule.population, options["entity"]))
        return {"name": self.name, "entity": unit, **values, **judged}, promised

    def _sides(self, formula: object) -> tuple[str, str]:
        """The two sums or counts that a formula divides, refused if it is anything else."""
        names = tuple(
            getattr(getattr(formula, side, None), "name", None) for side in ("left", "right")
        )
        known = all(name in self.catalog.measures for name in names)
        if known and formula.operator == "/":
            return names
        reason = "of formulas, an experiment compares the ratio of two named sums or row counts"
        route = "a per_unit_mean in the shared file, or a column that the sql of a fact source "
        route += "makes for each row and a metric under metrics: adds up"
        self._unsupported(reason, route)

    def _measured(self, name: str, options: Mapping) -> tuple[dict, str, tuple[str, str]]:
        """A sum or count as a reference to a fact; its unit's column, and its fact's row key."""
        measure = self.catalog.measures[name]
        there = self.catalog.sources[measure.source]
        source = self.sources.get(self.held["sources"].get(measure.source))
        if source is None:
            raise Faulty(f"{KEY}.sources names no fact source for {measure.source!r}")
        here, wanted = source["name"], self.held["measures"].get(name)
        fact = next((one for one in source["facts"] if one["name"] == wanted), None)
        if fact is None:
            raise Faulty(f"{KEY}.measures names no fact of {here!r} for {name!r}")
        unit = there.entities.get(options["entity"])
        if unit is None or unit not in source["entities"]:
            reason = f"{measure.source!r} and {here!r} have no column in common for it"
            raise Faulty(reason, "entity")
        if there.time != source["timestamp_column"]:
            raise Faulty(f"the time of {measure.source!r} is {there.time!r}, and not of {here!r}")
        if measure.sum is not None and (measure.sum, "error") != (fact["column"], fact["missing"]):
            reason = f"{name!r} adds up {measure.sum!r}, so the fact {wanted!r} needs that column"
            raise Faulty(f"{reason} and missing: error")
        if measure.count_rows and fact["missing"] == "skip":
            raise Faulty(f"{name!r} counts every row, so {wanted!r} cannot have missing: skip")
        ref = {
            "fact": wanted,
            "aggregation": "count" if measure.sum is None else "sum",
            "window_days": options["window_days"],
            "filters": self._filters(measure, there, source),
        }
        return ref, unit, (wanted, there.row_key)

    def _filters(self, measure: object, there: object, source: Mapping) -> list[dict]:
        if measure.filter is None:
            return []
        found = []
        for one in self.catalog.filters[measure.filter].conditions:
            dimension = there.dimensions.get(one.dimension)
            if dimension is None:
                reason = f"the filter {measure.filter!r} reads {one.dimension!r} through a join"
                route = "the metric under metrics:, with that table among the dims: of its source"
                self._unsupported(reason, route)
            dtype = DTYPES.get(dimension.type)
            if dtype is None:
                reason = f"the filter {measure.filter!r} compares a {dimension.type}"
                route = "the metric under metrics:, with a filter on a property of dtype: date"
                self._unsupported(reason, route)
            fits = [
                each["name"]
                for each in source["properties"]
                if (each["column"], each["dtype"]) == (dimension.column, dtype)
            ]
            if len(fits) != 1:
                reason = f"the filter {measure.filter!r} needs one property of {source['name']!r} "
                raise Faulty(f"{reason}with column: {dimension.column} and dtype: {dtype}")
            values = one.value if isinstance(one.value, tuple) else (one.value,)
            found.append({"property": fits[0], "op": COMPARISONS[one.op], "values": values})
        return found

    def _roster(self, name: str, entity: str) -> tuple[str, str]:
        population = self.catalog.populations[name]
        if population.entity != entity:
            raise Faulty(f"its population {name!r} is of {population.entity!r}", "entity")
        source = self.catalog.sources[population.source]
        return source.table, source.row_key

    def _conversion_window(self, pair: tuple) -> NoReturn:
        """A conversion's pair, refused with the route its kind takes under metrics:."""
        window = band_days(pair)
        if window is None:
            raise Faulty(WINDOW_WORDS)
        first, after = window
        if first == 0:
            route = f"the metric under metrics:, with window_days: {after}"
            self._unsupported("a window from the day of entry is one number", route)
        route = f"the metric under metrics:, as type: retention with threshold_days: {list(pair)}"
        self._unsupported("a conversion from a later day on is retention", route)

    def _unsupported(self, reason: str, route: str) -> NoReturn:
        details = {"file": self.block.file}
        refuse(
            "unsupported",
            field="path",
            value=self.place,
            route=route,
            reason=reason,
            details=details,
        )


# What is checked on the rows. `counts` is one row, of numbers that are all 0 where a promise holds.


@dataclass(frozen=True, slots=True, eq=False)
class RowKey:
    """Every event has a key that no other has, a unit and a time."""

    source: str
    events: object  # `incr.measure.Events` of one fact
    key: str

    @property
    def table(self) -> object:
        return self.events.table

    def counts(self, steps: object) -> object:
        table = self.table
        return table.aggregate(
            no_key=table[self.key].isnull().sum(),
            repeated=table[self.key].count() - table[self.key].nunique(),
            no_unit=table[steps.said.unit].isnull().sum(),
            no_time=table[self.events.time].isnull().sum(),
        )

    def check(self, counts: Mapping[str, int]) -> None:
        reasons = {
            "repeated": "two events have the same key, so one may count twice",
            "no_key": "events have no key, so nobody can tell whether one counts twice",
            "no_unit": "events have no unit, so a total may lack them",
            "no_time": "events have no time, so a total may lack them",
        }
        for name, reason in reasons.items():
            if rows := counts[name]:
                refuse(
                    "duplicate_units" if name == "repeated" else "missing_values",
                    field="row_key",
                    value=self.key,
                    route="a fact source with one row for each key, its unit and its time filled",
                    reason=reason,
                    details={"source": self.source, "rows": rows},
                )


@dataclass(frozen=True, slots=True, eq=False)
class Roster:
    """The units that count are exactly those of the experiment, each once."""

    name: str  # as the shared file writes it
    table: object
    key: str

    def counts(self, steps: object) -> object:
        if steps.said.trigger is not None:
            reason = f"{self.name!r} says which units count, and a trigger picks others"
            route = "the experiment without trigger:, or the metric under metrics:"
            refuse("unsupported", field="trigger", value=self.name, route=route, reason=reason)
        listed = self.table[self.key]
        mine, theirs = steps.enrolled.unit.type(), listed.type()
        if mine.copy(nullable=True) != theirs.copy(nullable=True):
            route, reason = (
                f"{self.name!r} with its units cast to {mine}",
                "units are matched by it",
            )
            details = {"exposures": str(mine), "population": str(theirs)}
            refuse(
                "invalid_option",
                field="population",
                value=self.name,
                route=route,
                reason=reason,
                details=details,
            )
        zero, one = ibis.literal(0), ibis.literal(1)
        rows = ibis.union(
            self.table.select(unit=listed.cast(mine), listed=one, enrolled=zero),
            steps.enrolled.select("unit", listed=zero, enrolled=one),
            distinct=False,
        )
        units = rows.group_by("unit").aggregate(
            listed=rows.listed.sum(), enrolled=rows.enrolled.sum()
        )
        known = units.unit.notnull()
        return units.aggregate(
            no_unit=units.count(where=~known),
            repeated=units.count(where=known & (units.listed > 1)),
            not_enrolled=units.count(where=known & (units.enrolled == 0)),
            not_listed=units.count(where=units.listed == 0),
        )

    def check(self, counts: Mapping[str, int]) -> None:
        if not any(counts.values()):
            return
        code, reason = "unmatched_rows", "it does not hold exactly the units of the experiment"
        if counts["no_unit"]:
            code, reason = "missing_values", "it has rows without a unit"
        elif counts["repeated"]:
            code, reason = "duplicate_units", "it has two rows for one unit"
        route = "a table with one row for each unit enrolled and no other, or the metric under "
        route += "metrics:, which counts every unit enrolled"
        refuse(
            code, field="population", value=self.name, route=route, reason=reason, details=counts
        )
