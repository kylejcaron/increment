"""Experiments defined in YAML: their files checked as a whole, then an `Exposures` and a `Spec`.

The files name facts (events of one kind in a source, with their value), exposures, metrics and
experiments. Section numbers are those of docs/development/methods/warehouse_defs.md.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from functools import reduce
from operator import and_
from os import PathLike

import ibis
import sqlglot

from increment import metrics as kinds
from increment.design import Encouragement, Observational, Randomized, Sequential
from increment.errors import IncrementError, refuse
from increment.metrics import Metric
from increment.spec import Spec, load_value
from increment.stored import fitting, like, said_by, spelled, table_named
from increment.warehouse import shared
from increment.warehouse.exposures import LATEST, Exposures, read_day
from increment.warehouse.files import Faults, faulty, files_at, read_files, shaped, unsafe
from increment.warehouse.held import (
    RESERVED,
    VALIDITY,
    Held,
    better,
    blame,
    facts_of,
    local,
    methods,
    roles,
    same,
)
from increment.warehouse.measure import Events, Measure, counts_from_zero
from increment.warehouse.statement import PREFIX, Statement

# What a fact's own words are here.
KINDS = {
    "sum": "total",
    "count": "count",
    "count_distinct": "distinct",
    "avg_event": "average",
    "avg_calendar_day": "daily_average",
    "min": "min",
    "max": "max",
}
MISSING = {"error": "refuse", "zero": "zero", "skip": "skip"}
FILLED = {
    "impute": "mean",
    "zero": "zero",
    "refuse": "refuse",
    "impute-indicator": "indicator",
}
LAWS = {  # of a prior: its name and its numbers here
    "normal": ("Normal", {"mu": "mean", "sigma": "sd"}),
    "student_t": ("StudentT", {"nu": "df", "scale": "scale"}),
    "normal_mixture": ("Mixture", {"weights": "weights", "means": "means", "sigmas": "sds"}),
}
TESTS = {  # of a filter: a column and the values it names
    "equals": lambda held, values: held == values[0],
    "not_equals": lambda held, values: held != values[0],
    "in": lambda held, values: held.isin(values),
    "not_in": lambda held, values: held.notin(values),
    "gt": lambda held, values: held > values[0],
    "gte": lambda held, values: held >= values[0],
    "lt": lambda held, values: held < values[0],
    "lte": lambda held, values: held <= values[0],
    "between": lambda held, values: held.between(*values),
}
FAR = datetime(9999, 12, 31, tzinfo=UTC)


def load(path: str | PathLike, con: object = None) -> "Definitions":
    """The definitions in a YAML file or in every one of a directory, checked as a whole.

    Without `con`, a connection of Ibis, they give a `Spec` but no `Exposures`. The SQL in a file
    changes nothing, and can read whatever `con` may read: a file from someone you do not trust
    needs a connection that may read little.
    """
    if con is not None and not isinstance(con, ibis.backends.BaseBackend):
        route = "con=<a connection of Ibis, such as ibis.duckdb.connect('<file>')>"
        refuse("invalid_option", field="con", value=con, route=route)
    files = files_at(path)
    block = shared.find(files, path)
    if block is not None:
        files = [file for file in files if file.resolve() not in block.others]
    alone, items = read_files(files)
    faults = Faults()
    for name in alone:
        if name not in ("dialect", "week_start", "day_boundary", shared.KEY):
            faults.add(None, name, "there is no such section")
    dialect, boundary = alone.get("dialect"), alone.get("day_boundary", "UTC")
    if dialect is not None and not isinstance(dialect, str):
        faults.add(None, "dialect", "it must be the name of an SQL dialect, such as duckdb")
    if alone.get("week_start", "monday") not in ("monday", "sunday"):
        faults.add(None, "week_start", "it must be monday or sunday")
    held = {section: shaped(found, faults) for section, found in items.items()}
    _check_sql(held, dialect, con, faults)
    faults.check()
    if block is not None:
        held["metrics"] += shared.entries(block, held["fact_sources"], faults)
        faults.check()
    checked = Held(held, boundary)
    checked.check(faults)
    faults.check()
    return Definitions(checked, dialect, con)


class Definitions:
    """Checked definitions: `exposures(name)` and `spec(name)` give what `incr.analyze` takes."""

    def __init__(self, held: Held, dialect: str | None, con: object) -> None:
        self._held, self._dialect, self._con = held, dialect, con

    @property
    def experiments(self) -> tuple[str, ...]:
        """The names of the experiments, as written."""
        return tuple(self._held.experiments)

    @property
    def metrics(self) -> tuple[str, ...]:
        """The names of the metrics, as written."""
        return tuple(self._held.metrics)

    def __repr__(self) -> str:
        """What there is by name, and the breakouts, which no call reads unasked."""
        lines = [f"Definitions(experiments={self.experiments}, metrics={self.metrics})"]
        for name, one in self._held.experiments.items():
            names = self._measured(one) if one["breakouts"] else {}
            by = [names["trait", each["property"], each["source"]] for each in one["breakouts"]]
            if by:
                asked = " or ".join(f"by={column!r}" for column in by)
                lines.append(f"  breakouts of {name!r}: only with {asked} in incr.analyze")
        return "\n".join(lines)

    # What an experiment is as a spec (§4)

    def description(self, name: str | None = None) -> str | None:
        """What an experiment is for, in its author's words; None when its file gives none."""
        return self._held.named(name)["description"]

    def spec(self, name: str | None = None) -> Spec:
        """The analysis of an experiment: its metrics by role, its design and its levels.

        A method beside the deciding one becomes a metric of its own without a role, named
        `<metric> (<method>)`.
        """
        one = self._held.named(name)
        plan, found = one["plan"], []
        for role, given in roles(plan):
            decides = given["decision_method"]
            found.append(self._metric(one, given, decides, role))
            for method in given["sensitivity_methods"]:
                found.append(self._metric(one, given, method, None))
        spread, looks = plan["view_multiplicity"] or {}, plan["inference"]
        correction = {"bh": "fdr"}.get(spread.get("correction"), spread.get("correction"))
        return Spec(
            metrics=found,
            control=one["control_group"],
            design=self._design(one),
            alpha=plan["alpha"],
            alternative=plan["alternative"],
            fdr=plan["q"],
            segment_correction=correction,
            segment_fdr=(spread.get("q") or 0.10) if correction == "fdr" else None,
            sequential=None if looks is None else _sequential(looks, plan["compliance"]),
        )

    def _metric(self, one: dict, given: dict, method: dict | None, role: str | None) -> Metric:
        """A metric of an experiment under one method."""
        names = self._measured(one)
        held, method = self._held.metrics[given["metric"]], method or {}
        kind = held["type"]
        limits = held.get("winsorization") or {}
        if any(limits.get(f"{side}_percentile") for side in ("lower", "upper")):
            reason = "a cap taken from the data being compared has no exact interval"
            route = "upper_value: <a number, such as that percentile before the experiment>"
            refuse("unsupported", field="cap", value=given["metric"], route=route, reason=reason)
        options: dict[str, object] = {"role": role, "better": better(held)}
        if kind != "quantile":
            margins = given if given["margin"] or given["margin_abs"] else held
            options |= {"margin_lift": margins["margin"], "margin_diff": margins["margin_abs"]}
        if kind == "mean":
            options |= {"cap": limits.get("upper_value"), "floor": limits.get("lower_value")}
        if held["description"].strip():
            options["description"] = held["description"]
        if method.get("conversion_inference") == "finite_sample":
            options["method"] = "exact"
        if method.get("variance_reduction", "none") != "none":
            covariates = method["covariates"] or ()
            keys = [_covariate_key(each) for each in covariates] or [("before", held["name"])]
            options["covariate"] = [names[key] for key in keys]
            gaps = {FILLED[each["missing"]] for each in covariates} or {"zero"}
            if len(gaps) > 1:
                route = "one rule in missing: for all covariates of a method"
                value = ", ".join(sorted(gaps))
                refuse("unsupported", field="covariate_missing", value=value, route=route)
            options["covariate_missing"] = gaps.pop()
        if given["prior"] is not None:
            options["prior"] = _prior(given["prior"], (one["design"] or {}).get("mechanism"))
        name, label = held["name"], method.get("name")
        columns = [names["outcome", name, side] for side in _sides(held)]
        if kind == "quantile":
            options["q"] = held["quantile"]
        made = {"retention": "conversion"}.get(kind, kind)
        shown = name if role is not None else f"{name} ({label})"
        given_options = {key: value for key, value in options.items() if value is not None}
        return getattr(kinds, made)(*columns, name=shown, **given_options)

    def _measured(self, one: dict) -> dict[tuple, str]:
        """Everything an experiment measures on a unit, by what it is, and the name each gets.

        A name that two different things want gets a number after its second use.
        """
        wanted: dict[tuple, str] = {}
        for _, given in roles(one["plan"]):
            metric = self._held.metrics[given["metric"]]
            name = metric["name"]
            for side in _sides(metric):
                wanted["outcome", name, side] = f"{name}_{side}" if side else name
            if one["n_pre_periods"] and metric["type"] != "quantile":
                wanted["before", name] = f"{name}_before"
            for method in methods(given):
                for covariate in method["covariates"] or ():
                    wanted[_covariate_key(covariate)] = covariate["name"]
        design = one["design"] or {}
        for sought in (*one["breakouts"], *one["factors"], *(design.get("covariates") or ())):
            wanted["trait", sought["property"], sought["source"]] = sought["property"]
        if design.get("mechanism") == "encouragement":
            wanted["uptake", design["uptake"]["fact"]] = f"{design['uptake']['fact']}_taken_up"
        found: dict[tuple, str] = {}
        for key, name in wanted.items():
            taken, number = {*found.values(), *RESERVED, "group_id", one["unit"]}, 2
            own = name
            while own in taken:
                own, number = f"{name}_{number}", number + 1
            found[key] = own
        return found

    def _design(self, one: dict) -> object:
        design, names = one["design"] or {}, self._measured(one)
        shares = {"allocation": one["allocation"], "scheme": one["allocation_scheme"]}
        kind = design.get("mechanism")
        if kind == "switchback":
            route = "incr.switchback.Schedule(<law>, log=con.table('<log>'), ...) as design="
            refuse("unsupported", field="design", value=kind, route=route)
        if kind == "observational":
            sought = [("trait", each["property"], each["source"]) for each in design["covariates"]]
            adjust = [names[key] for key in sought]
            return Observational(adjust=adjust, cluster=one["cluster"])
        if kind == "encouragement":
            exclusion = design["exclusion_restriction"]
            return Encouragement(
                uptake=names["uptake", design["uptake"]["fact"]],
                uptake_days=design["uptake"]["window_days"],
                one_sided=design["one_sided"],
                exclusion=exclusion and exclusion["justification"],
                cluster=one["cluster"],
                **shares,
            )
        return Randomized(cluster=one["cluster"], **shares)

    # What an experiment is as exposures (§3)

    def exposures(
        self,
        name: str | None = None,
        *,
        observed_through: date | str = LATEST,
        conflicting: str = "refuse",
    ) -> Exposures:
        """The units of an experiment and a measure for each metric and property it names.

        How far each table is loaded is read from its last row, unless `observed_through` says it;
        nothing after the experiment's own last day is read either way.
        Dimensions that are joined are looked at once, for rows that would be matched twice.
        """
        one = self._held.named(name)
        if self._con is None:
            route = "incr.warehouse.load(<path>, con=<an Ibis connection>)"
            refuse("missing_option", field="con", value=None, route=route)
        read = _Reader(self._held, one, self._dialect, self._con)
        table, columns = read.log(one["exposure"])
        offset = self._held.clock(one)
        days = {
            name: None if one[name] is None else local(one[name], offset)
            for name in ("start", "end", "observation_end")
        }
        latest, last = observed_through == LATEST, days.pop("observation_end") or days["end"]
        if not latest and observed_through is not None and last is not None:
            observed_through = min(read_day("observed_through", observed_through), last)
        return Exposures(
            table,
            **columns,
            **days,
            observed_through=observed_through,
            observation_end=last if latest else None,
            measures={name: read.of(key) for key, name in self._measured(one).items()},
            trigger=read.trigger(),
            utc_offset=offset / timedelta(hours=1),
            conflicting=conflicting,
        )


class _Reader:
    """The tables behind the definitions of one experiment, as Ibis expressions."""

    def __init__(self, held: Held, one: dict, dialect: str | None, con: object) -> None:
        self.held, self.one, self.dialect, self.con = held, one, dialect, con
        self.query = Statement(con, held.clock(one))
        self.tables: dict[str, object] = {}

    def sql(self, item: Mapping, names: Iterable[str]) -> object:
        """The table of a query in the files, its columns spelled as in `names`: Snowflake gives in
        capitals what the query writes without quotes.
        """
        try:
            with fitting(self.con):
                table = self.con.sql(item["sql"], dialect=self.dialect)
        except IncrementError:
            raise
        except Exception as fault:  # each warehouse has errors of its own
            reason = f"{self.con.name} cannot run its sql: {said_by(fault)}"
            faulty(item["item"].file, item["item"].place, reason)
        names = dict.fromkeys(names)
        found = {spelled(name, table.columns): name for name in names}
        found = {name: held for held, name in found.items() if held not in (None, *names)}
        return table.rename(found) if found else table

    def source(self, source: dict, *, events: bool = True) -> object:
        """A source of facts with the dimensions it names joined to it."""
        name = source["name"]
        if name not in self.tables:
            columns = [source["timestamp_column"], *source["entities"]]
            columns += [one["column"] for one in source["properties"]]
            columns += [one["column"] for one in source["facts"] if one["column"] is not None]
            table = self.sql(source, [*columns, *self.asked(source)])
            _check_has(source, table, columns)
            for dim in source["dims"]:
                table = self.joined(source, table, self.held.dims[dim])
            self.tables[name] = table
        if events:
            _check_has(source, self.tables[name], ["event"])
        return self.tables[name]

    def asked(self, source: dict) -> Iterable[str]:
        """The columns a source may have that its own entry does not name."""
        facts = {one["name"] for one in source["facts"]}
        said = [one["promised"] for one in self.held.metrics.values() if one.get("promised")]
        keys = [column for one in said for fact, column in one.keys if fact in facts]
        cluster = self.one["cluster"]
        return "event", "group_id", "experiment_id", *keys, *([cluster] if cluster else [])

    def joined(self, source: dict, table: object, dim: dict) -> object:
        """A dimension's properties beside each row, as they held at the row's time (§3.4)."""
        names = [one["name"] for one in dim["properties"]]
        key, validity = dim["entity"], dim["validity"]
        times = [value for name, value in (validity or {}).items() if name != "given" and value]
        columns = [key, *(one["column"] for one in dim["properties"]), *times]
        held = self.sql(dim, columns)
        _check_has(dim, held, columns)
        held = held.filter(held[key].notnull())  # it would match no row
        taken = {*names, *(VALIDITY if validity else ())} & {*table.columns}
        if taken:
            faulty(
                dim["item"].file,
                dim["item"].place,
                f"{source['name']!r} has columns of its own named {sorted(taken)}",
            )
        columns = {one["name"]: held[one["column"]] for one in dim["properties"]}
        if validity is None:
            right = held.select(held[key], **columns)
            twice = right.group_by(key).aggregate(rows=ibis._.count())
            self._check_once(dim, twice.filter(twice.rows > 1), "two rows for one entity")
            found = table.left_join(right, key, rname="{name}_right")
            return found.select(*table.columns, *names)
        if validity["changed_at"] is not None:
            since = self.query.instant(held[validity["changed_at"]])
            until = since.lead().over(ibis.window(group_by=held[key], order_by=since))
        else:
            since, until = (self.query.instant(held[validity[name]]) for name in VALIDITY)
        right = held.select(
            held[key], valid_from=since, valid_to=until.coalesce(like(FAR, until)), **columns
        )
        spans = ibis.window(group_by=right[key], order_by=[right.valid_from, right.valid_to])
        before = right.mutate(
            ended=right.valid_to.lag().over(spans), began=right.valid_from.lag().over(spans)
        )
        clash = (before.valid_from < before.ended) | (before.valid_from == before.began)
        self._check_once(dim, before.filter(clash), "two rows that hold at one time")
        at = self.query.instant(table[source["timestamp_column"]])
        found = table.left_join(
            right,
            [table[key] == right[key], at >= right.valid_from, at < right.valid_to],
            rname="{name}_right",
        )
        return found.select(*table.columns, *names)

    def _check_once(self, dim: dict, rows: object, reason: str) -> None:
        """Refuse a dimension that would repeat the rows it is joined to."""
        if self.con.execute(rows.count()):
            route = "the dimension with one row per entity and time"
            refuse("duplicate_units", field="dims", value=dim["name"], route=route, reason=reason)

    def log(self, name: str) -> tuple[object, dict[str, str]]:
        """The rows of an exposure that belong to the experiment, and its columns by role (§3.1)."""
        log, unit = self.held.logs[name], self.one["unit"]
        if log["sql"] is not None:
            columns, cluster = ["unit_id", "ts", "group_id"], self.one["cluster"]
            table = self.sql(log, [*columns, "experiment_id", *([cluster] if cluster else [])])
            _check_has(log, table, columns)
            if unit != "unit_id":  # events tables are matched by the unit's own name
                table = table.drop(*({unit} & {*table.columns})).rename({unit: "unit_id"})
            columns = {"unit": unit, "arm": "group_id", "exposed": "ts"}
        else:
            source, _ = self.held.facts[log["fact"]]
            table = self.source(source)
            arm = "group_id"
            if name == self.one["exposure"]:
                _check_has(source, table, [arm])
            table = self._keyed(table.filter(table.event == log["fact"]))
            if tests := self._filters(source, log["filters"], table):
                table = table.filter(tests)
            columns = {"unit": unit, "arm": arm, "exposed": source["timestamp_column"]}
            return table, columns
        return self._keyed(table), columns

    def _keyed(self, table: object) -> object:
        """The rows of this experiment, where any row says which it belongs to; else all."""
        if "experiment_id" not in table.columns:
            return table
        key = table.experiment_id
        if not key.type().is_string():
            route = "experiment_id cast to text in its sql"
            reason = "it names the experiment, and holds no text"
            details = {"type": str(key.type())}
            refuse(
                "invalid_option",
                field="sql",
                value="experiment_id",
                route=route,
                reason=reason,
                details=details,
            )
        # Not `any`, which Ibis takes over the rows so far in Snowflake and in BigQuery.
        table = table.mutate(**{f"{PREFIX}keyed": key.count().over(ibis.window()) > 0})
        mine = (table.experiment_id == self.one["name"]).coalesce(False)
        return table.filter(mine | ~table[f"{PREFIX}keyed"]).drop(f"{PREFIX}keyed")

    def _filters(self, source: dict, filters: Iterable[Mapping], table: object) -> list[object]:
        """The conditions of filters on a source's properties; a null meets none."""
        own = {one["name"]: one["column"] for one in source["properties"]}
        return [
            TESTS[one["op"]](table[own.get(one["property"], one["property"])], one["values"])
            for one in filters
        ]

    def events(self, name: str) -> tuple[Events, dict, dict]:
        """The events of a fact, its source and the fact; every use of it shares one table."""
        source, fact = self.held.facts[name]
        key = f"fact {name}"
        if key not in self.tables:
            table = self.source(source)
            self.tables[key] = Events(
                table.filter(table.event == name), time=source["timestamp_column"]
            )
        return self.tables[key], source, fact

    def measure(self, kind: str, ref: Mapping, **window: object) -> Measure:
        """A measure of a fact's rows that pass the filters of a reference."""
        events, source, fact = self.events(ref["fact"])
        tests = self._filters(source, ref.get("filters", ()), events.table)
        column = fact["column"]
        if column is not None and not counts_from_zero(events, column):
            reason = None if kind in ("count", "occurred", "distinct") else "holds no numbers"
            if kind == "distinct" and fact["missing"] == "zero":
                reason = "has no zero to stand for its empty cells: missing: is skip or error"
            if reason is not None:
                faulty(source["item"].file, source["item"].place, f"{column!r} {reason}")
        return Measure(
            kind,
            events,
            column,
            where=reduce(and_, tests) if tests else None,
            missing=MISSING[fact["missing"]],
            **window,
        )

    def of(self, key: tuple) -> Measure:
        """What `Definitions._measured` has under a key."""
        kind, *about = key
        if kind == "uptake":
            return Measure("occurred", self.events(about[0])[0])
        if kind == "trait":
            return self.trait({"property": about[0], "source": about[1]})
        if kind == "history":
            _, ref = about
            return self.history(ref.values, self.one["n_pre_periods"])
        metric = self.held.metrics[about[0]]
        refs = dict(zip(_sides(metric), facts_of(metric), strict=True))
        if kind == "before":
            return self.before(next(iter(refs.values())), self.one["n_pre_periods"])
        return self.outcome(metric, refs[about[1]])

    def outcome(self, metric: Mapping, ref: Mapping) -> Measure:
        """What a metric, or one side of a ratio, counts after exposure."""
        if metric["type"] == "retention":
            first, after = _band(metric)
            return self.measure("occurred", ref, first=first, after=after)
        days = ref["window_days"]
        first, after = days if isinstance(days, tuple) else (0, days)
        window = {"first": first, "after": after, "promises": self.promises(metric)}
        if metric["type"] == "conversion":
            return self.measure("occurred", ref, **window)
        kind = KINDS[ref["aggregation"]]
        no_rows = "missing" if kind == "average" else "zero"
        return self.measure(kind, ref, no_rows=no_rows, **window)

    def promises(self, metric: Mapping) -> tuple:
        """What the file of a shared metric says of its tables; each is counted once."""
        said = metric.get("promised")
        if said is None:
            return ()
        found = []
        for fact, column in said.keys:
            key = f"row key {column} of {fact}"
            if key not in self.tables:
                events, source, _ = self.events(fact)
                _check_has(source, events.table, [column])
                self.tables[key] = shared.RowKey(source["name"], events, column)
            found.append(self.tables[key])
        if said.roster is not None:
            key = "roster {} of {}".format(*said.roster)
            if key not in self.tables:
                self.tables[key] = self.roster(metric["item"], *said.roster)
            found.append(self.tables[key])
        return tuple(found)

    def roster(self, item: object, name: str, column: str) -> shared.Roster:
        """The table of the units that count, by its name, which may have a schema before it."""
        try:
            units = table_named(self.con, name)
        except Exception as fault:  # each warehouse has errors of its own
            reason = f"{self.con.name} cannot read its population {name!r}: {said_by(fault)}"
            faulty(item.file, item.place, reason)
        key = spelled(column, units.columns)
        if key is None:
            faulty(item.file, item.place, f"its population {name!r} has no column {column!r}")
        return shared.Roster(name, units, key)

    def before(self, ref: Mapping, days: int) -> Measure:
        """The covariate a metric brings itself: the sum of its rows before exposure (§4.3)."""
        kind = "count" if ref.get("aggregation", "count") == "count" else "total"
        events, _, fact = self.events(ref["fact"])
        if ref.get("aggregation") == "count_distinct" and not counts_from_zero(
            events, fact["column"]
        ):
            kind = "distinct"  # words have no sum
        return self.measure(kind, ref, pre_days=days)

    def history(self, ref: Mapping, days: int) -> Measure:
        """A covariate measured before exposure; a unit without a row has none."""
        return self.measure(KINDS[ref["aggregation"]], ref, pre_days=days, no_rows="missing")

    def trait(self, sought: Mapping) -> Measure:
        """A property of the unit: its latest value before exposure, or ever for a static one."""

        def fault(reason: str) -> None:
            item = self.one["item"]
            faulty(item.file, item.place, reason)

        source = self.held.place(self.one, sought, fault)
        held = self.held.properties(source)[sought["property"]]
        key = f"source {source['name']}"
        if key not in self.tables:
            table = self.source(source, events=False)
            self.tables[key] = Events(table, time=source["timestamp_column"])
        own = held in source["properties"]
        return Measure(
            "latest",
            self.tables[key],
            held["column"] if own else held["name"],
            pre_days=None if held["as_of"] == "static" else 0,
            no_rows="missing",
        )

    def trigger(self) -> Measure | None:
        if self.one["trigger"] is None:
            return None
        table, columns = self.log(self.one["trigger"])
        return Measure("occurred", Events(table, time=columns["exposed"]))


# Small readings


def _check_has(item: Mapping, table: object, columns: Iterable[str]) -> None:
    lacking = [name for name in dict.fromkeys(columns) if name not in table.columns]
    if lacking:
        faulty(item["item"].file, item["item"].place, f"its sql gives no column {lacking}")


def _check_sql(
    held: Mapping[str, list[dict]], dialect: str | None, con: object, faults: Faults
) -> None:
    """Refuse SQL that could do more than read, in the dialect that will run it."""
    if dialect is not None and not isinstance(dialect, str):
        return
    if dialect is not None and dialect not in sqlglot.Dialect.classes:
        faults.add(None, "dialect", f"{dialect!r} is no SQL dialect, such as duckdb or postgres")
        return
    if dialect is None and con is not None:
        dialect = getattr(con, "dialect", None) or con.name
    found = [one for part in ("fact_sources", "dim_sources", "exposures") for one in held[part]]
    ledgers = [(one, one["assignment_ledger"]) for one in held["experiments"]]
    for item, sql in [
        *((one, one["sql"]) for one in found),
        *((one, ledger["sql"]) for one, ledger in ledgers if ledger),
    ]:
        if sql is not None and (reason := unsafe(sql, dialect)):
            blame(faults, item, f"its sql must be one query that only reads: {reason}")


def _sides(metric: Mapping) -> tuple[str | None, ...]:
    """The parts of a metric that are measured each by itself."""
    return ("numerator", "denominator") if metric["type"] == "ratio" else (None,)


@dataclass(frozen=True)
class _Ref:
    """A reference to a fact as part of a key: equal when it was written the same."""

    text: str
    values: Mapping = field(compare=False)


def _covariate_key(covariate: Mapping) -> tuple:
    """What a covariate is: a trait of the unit, or a measure of what it did before."""
    if covariate["measure"] is None:
        return "trait", covariate["property"] or covariate["name"], covariate["source"]
    ref = covariate["measure"]
    return "history", covariate["name"], _Ref(repr(same(ref)), ref)


def _band(metric: Mapping) -> tuple[int, int | None]:
    days = metric["threshold_days"]
    return (days, None) if isinstance(days, int) else days


def _sequential(looks: Mapping, compliance: object) -> Sequential:
    said = {**looks, "compliance": compliance}
    for name in ("registration", "triggered_registration", "adjustments", "compliance"):
        if said[name]:
            route = "without it, and an adjusted outcome as a column where it adjusted"
            refuse("unsupported", field="sequential", value=name, route=route)
    segments = looks["segments"] or None
    if looks["kind"] == "always_valid":
        return Sequential(method="exact", baseline_rate=looks["baseline_rate"], segments=segments)
    units = looks["expected_decision_sample_size"]
    return Sequential(method="asymptotic", expected_units=units, segments=segments)


def _prior(given: Mapping, design: str | None) -> object:
    """A prior, as the unit of priors reads it. One without a scale is on the log ratio, and on the
    lift where arms were chosen.
    """
    shape, words = LAWS[given["type"]]
    on = given["on"] or ("lift" if design == "observational" else "log_ratio")
    held = {new: given[old] for old, new in words.items()}
    return load_value({"kind": "prior", "shape": shape, "on": on, **held})
