"""Definitions in YAML files: reading them, the shape of every section, and SQL that only reads."""

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from os import PathLike
from pathlib import Path
from typing import NoReturn

import yaml

from increment.errors import refuse

SECTIONS = ("fact_sources", "dim_sources", "exposures", "metrics", "experiments")
AGGREGATIONS = ("sum", "count", "count_distinct", "avg_event", "avg_calendar_day", "min", "max")
COMPARISONS = ("equals", "not_equals", "gt", "gte", "lt", "lte")
YES_NO = {"true": True, "yes": True, "on": True, "y": True, "t": True, "1": True}
YES_NO |= {"false": False, "no": False, "off": False, "n": False, "f": False, "0": False}


class Faulty(Exception):
    """A value of the wrong shape: where it is, inside the item it belongs to, and what is wrong."""

    def __init__(self, reason: str, *where: str) -> None:
        super().__init__(reason)
        self.reason, self.where = reason, where


def within(place: str, fault: Faulty) -> str:
    """The place of a fault inside an item: `metrics[0] (spend).filters[1].op`."""
    return ".".join([place, *fault.where]).replace(".[", "[")


@dataclass
class Faults:
    """What is wrong in a set of files, all of it reported at once."""

    found: list[tuple[str | None, str, str]] = field(default_factory=list)  # file, place, reason

    def add(self, file: str | None, place: str, reason: str) -> None:
        if (file, place, reason) not in self.found:
            self.found.append((file, place, reason))

    def check(self) -> None:
        """Refuse the files when there is any fault."""
        if self.found:
            file, place, reason = self.found[0]
            more = tuple(
                f"{Path(where).name if where else 'all files'}: {item}: {why}"
                for where, item, why in self.found[1:]
            )
            faulty(file, place, reason, **({"more": more} if more else {}))


def faulty(file: str | None, place: str, reason: str, **details: object) -> NoReturn:
    route = "the definition repaired in its file"
    details = {"file": file, **details}
    refuse(
        "invalid_definition", field="path", value=place, route=route, reason=reason, details=details
    )


# Reading files


class _Loader(yaml.SafeLoader):
    """YAML without repeated keys, of which the parser would keep the last in silence."""


def _mapping(loader: yaml.SafeLoader, node: yaml.Node, deep: bool = False) -> dict:  # noqa: FBT001, FBT002
    seen, merged = [], 0
    for key, _ in node.value:
        if key.tag == "tag:yaml.org,2002:merge":
            merged += 1
            name = "<<" if merged > 1 else None
        else:
            name = loader.construct_object(key, deep=deep)
        if name in seen and name is not None or merged > 1:
            raise yaml.constructor.ConstructorError(None, None, f"{name!r} twice", key.start_mark)
        seen.append(name)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


@dataclass(frozen=True)
class Item:
    """One entry of a section, and where it was written."""

    section: str
    values: Mapping[str, object]
    file: str
    at: int
    own: str | None = None  # its place, where that is no entry of a list

    @property
    def place(self) -> str:
        if self.own is not None:
            return self.own
        name = self.values.get("name")
        return f"{self.section}[{self.at}]" + (f" ({name})" if isinstance(name, str) else "")


def files_at(path: str | PathLike) -> list[Path]:
    """The file at a path, or every one of a directory."""
    if not isinstance(path, str | PathLike):
        route = "path='<a YAML file, or a directory of them>'"
        refuse("invalid_option", field="path", value=path, route=route)
    path = Path(path)
    files = [path]
    if path.is_dir():
        files = sorted({*path.rglob("*.yaml"), *path.rglob("*.yml")})
    if not files or not path.exists():
        route, reason = "path='<a YAML file, or a directory of them>'", "no definitions are there"
        refuse("invalid_definition", field="path", value=str(path), route=route, reason=reason)
    return files


def read_files(files: Iterable[Path]) -> tuple[dict[str, object], dict[str, list[Item]]]:
    """The keys that stand alone, and the items of every section, of all files together."""
    alone: dict[str, object] = {}
    held: dict[str, list[Item]] = {name: [] for name in SECTIONS}
    for file in files:
        for key, value in read_file(file).items():
            if key not in SECTIONS:
                if key in alone:
                    faulty(str(file), str(key), "another file declares it too")
                alone[key] = value
            elif not isinstance(value, list) or not all(isinstance(one, dict) for one in value):
                faulty(str(file), key, "it must be a list of entries with names and values")
            else:
                held[key] += [Item(key, one, str(file), at) for at, one in enumerate(value)]
    return alone, held


def read_file(path: Path) -> dict:
    try:
        found = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
    except (yaml.YAMLError, UnicodeDecodeError, TypeError) as fault:
        mark = getattr(fault, "problem_mark", None)
        place = f"line {mark.line + 1}" if mark else "the file"
        faulty(str(path), place, f"it is not YAML: {getattr(fault, 'problem', None) or fault}")
    if not isinstance(found, dict):
        faulty(str(path), "the file", "it holds no sections")
    return found


# The shape of a value: each takes what YAML gave and returns it as we use it, or raises Faulty

Shape = Callable[[object], object]


def text(value: object) -> str:
    if not isinstance(value, str):
        raise Faulty("it is not text")
    return value


def filled(value: object) -> str:
    if not text(value).strip():
        raise Faulty("it is empty")
    return value


def whole(least: int | None = None) -> Shape:
    def shape(value: object) -> int:
        try:
            held = None if isinstance(value, bool) else float(value)
        except (TypeError, ValueError):
            held = None
        if held is None or not held.is_integer():
            raise Faulty("it is not a whole number")
        if least is not None and held < least:
            raise Faulty(f"it is below {least}")
        return int(held)

    return shape


def number(above: float = -math.inf, below: float = math.inf) -> Shape:
    def shape(value: object) -> float:
        try:
            held = None if isinstance(value, bool) else float(value)
        except (TypeError, ValueError):
            held = None
        if held is None or not math.isfinite(held):
            raise Faulty("it is not a finite number")
        if not above < held < below:
            limits = f"between {above:g} and {below:g}" if below < math.inf else f"above {above:g}"
            raise Faulty(f"it is not {limits}")
        return held

    return shape


def flag(value: object) -> bool:
    if isinstance(value, bool):
        return value
    held = YES_NO.get(str(value).lower()) if isinstance(value, str | int | float) else None
    if held is None:
        raise Faulty("it is not true or false")
    return held


def one_of(*words: str) -> Shape:
    def shape(value: object) -> str:
        if value not in words or not isinstance(value, str):
            raise Faulty(f"it is none of {', '.join(words)}")
        return value

    return shape


def many(shape: Shape, least: int = 0) -> Shape:
    def shaped(value: object) -> tuple:
        if not isinstance(value, list | tuple) or len(value) < least:
            raise Faulty("it is not a list" + (f" with at least {least} in it" if least else ""))
        found = []
        for at, one in enumerate(value):
            try:
                found.append(shape(one))
            except Faulty as fault:
                raise Faulty(fault.reason, f"[{at}]", *fault.where) from None
        return tuple(found)

    return shaped


def pairs(shape: Shape) -> Shape:
    def shaped(value: object) -> dict:
        if not isinstance(value, dict) or not all(isinstance(name, str) for name in value):
            raise Faulty("it is not names with a value each, such as {a: 1, b: 1}")
        found = {}
        for name, one in value.items():
            try:
                found[name] = shape(one)
            except Faulty as fault:
                raise Faulty(fault.reason, name, *fault.where) from None
        return found

    return shaped


def scalar(value: object) -> object:
    if not isinstance(value, str | int | float) or value != value or value in (math.inf, -math.inf):
        raise Faulty("it is not text, a finite number, true or false")
    return value


def instant(value: object) -> datetime:
    """A day or a time, as YAML reads it or as ISO text; a day is its midnight."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    try:
        if not isinstance(value, str) or value.strip().lstrip("+-").isdigit():
            raise ValueError
        return datetime.fromisoformat(value)
    except ValueError:
        raise Faulty("it is not a day such as 2025-01-15") from None


def anything(value: object) -> object:
    return value


# A key a Python call has, or a reader expects, that the file spells another way.
SPELLED = {"margin_diff": "margin_abs"}


@dataclass(frozen=True)
class Record:
    """An entry with named values: which it must have, which it may have, and what they are."""

    must: Mapping[str, Shape]
    may: Mapping[str, tuple[Shape, object]] = field(default_factory=dict)  # name -> shape, default
    empty: tuple[str, ...] = ()  # of `must`, the names whose value may be null

    def __call__(self, value: object) -> dict[str, object]:
        """The entry with every name it may have; `given` keeps those that were written."""
        if not isinstance(value, dict):
            raise Faulty("it is not an entry with names and values")
        for name in value:
            if name not in self.must and name not in self.may:
                spelled = SPELLED.get(name)
                taken = spelled in self.must or spelled in self.may
                hint = f"; the file takes {spelled!r}" if taken else ""
                raise Faulty(f"there is no {name!r} here{hint}", str(name))
        found: dict[str, object] = {"given": frozenset(value)}
        for name, shape in self.must.items():
            if name not in value:
                raise Faulty(f"{name!r} is missing", name)
            found[name] = self._made(name, shape, value[name], name in self.empty)
        for name, (shape, default) in self.may.items():
            given = name in value
            nullable = default is None
            found[name] = self._made(name, shape, value[name], nullable) if given else default
        return found

    @staticmethod
    def _made(name: str, shape: Shape, value: object, nullable: bool) -> object:  # noqa: FBT001
        if value is None and nullable:
            return None
        try:
            return shape(value)
        except Faulty as fault:
            raise Faulty(fault.reason, name, *fault.where) from None


def optional(shape: Shape, default: object = None) -> tuple[Shape, object]:
    return shape, default


FILTER = Record(
    {
        "property": text,
        "op": one_of(*COMPARISONS, "in", "not_in", "between"),
        "values": many(scalar),
    }
)
FACT = Record(
    {"name": text},
    {
        "column": optional(text),
        "description": optional(text),
        "missing": optional(one_of("error", "zero", "skip"), "error"),
    },
)
PROPERTY = Record(
    {"name": text, "column": text},
    {
        "description": optional(text),
        "dtype": optional(one_of("string", "int", "float", "bool", "date"), "string"),
        "as_of": optional(one_of("event_time", "pre_exposure", "static"), "event_time"),
    },
)


WINDOW_WORDS = (
    "window_days must be a number of days, such as 7, or a day and a later one, such as [21, 28]"
)


def days(least: int | None = None) -> Shape:
    """A whole number of days, or a list of two whole numbers: a day and a later one."""
    number, pair = whole(least), many(whole(), 2)

    def shape(value: object) -> int | tuple:
        if not isinstance(value, list | tuple):
            return number(value)
        if len(value) != 2:
            raise Faulty(
                f"it is a list of {len(value)}; a window is one number, or a pair such as [21, 28]"
            )
        return pair(value)

    return shape


WINDOW = {"filters": optional(many(FILTER), ()), "window_days": optional(days(1))}
MEASURE = Record({"fact": text}, WINDOW | {"aggregation": optional(one_of(*AGGREGATIONS), "count")})
NAMED = {
    "description": optional(text, ""),
    "preferred_direction": optional(one_of("increase", "decrease", "neutral"), "increase"),
}
MARGINS = {"margin": optional(number(above=0)), "margin_abs": optional(number(above=0))}
JUDGED = NAMED | MARGINS | {"rollout_cost": optional(number(above=-1))}
AGGREGATED = {"aggregation": optional(one_of(*AGGREGATIONS), "count")}
FRACTION = number(above=0, below=1)
LIMITS = Record(
    {},
    {
        "lower_percentile": optional(FRACTION),
        "upper_percentile": optional(FRACTION),
        "lower_value": optional(number()),
        "upper_value": optional(number()),
        "support": optional(anything),
        "inference": optional(anything),
    },
)


METRICS = {
    "mean": Record(
        {"name": text, "entity": text, "fact": text},
        JUDGED | WINDOW | AGGREGATED | {"winsorization": optional(LIMITS)},
    ),
    "conversion": Record({"name": text, "entity": text, "fact": text}, JUDGED | WINDOW),
    "retention": Record(
        {"name": text, "entity": text, "fact": text, "threshold_days": days()},
        JUDGED | WINDOW | {"window_days": optional(whole())},
    ),
    "ratio": Record(
        {"name": text, "entity": text, "numerator": MEASURE, "denominator": MEASURE}, JUDGED
    ),
    "quantile": Record(
        {"name": text, "entity": text, "fact": text, "quantile": FRACTION},
        JUDGED | WINDOW | AGGREGATED,
    ),
    "total": Record({"name": text, "fact": text}, NAMED | WINDOW | AGGREGATED),
    "active": Record({"name": text, "entity": text, "fact": text}, JUDGED | WINDOW),
}


def metric(value: Mapping[str, object]) -> dict[str, object]:
    """A metric, whose `type` says which names it has."""
    return tagged(value, "type", METRICS)


COVARIATE = Record(
    {"name": filled, "kind": one_of("continuous", "categorical")},
    {
        "missing": optional(one_of("impute", "zero", "refuse", "impute-indicator"), "refuse"),
        "property": optional(text),
        "source": optional(text),
        "measure": optional(MEASURE),
    },
)
METHOD = Record(
    {"name": text},
    {
        "variance_reduction": optional(one_of("none", "cuped", "cuped_multicovariate"), "none"),
        "conversion_inference": optional(one_of("auto", "finite_sample"), "auto"),
        "covariates": optional(many(COVARIATE)),
        "procedure": optional(one_of("unadjusted")),
    },
)


def tagged(value: object, tag: str, shapes: Mapping[str, Record]) -> dict[str, object]:
    """An entry in which the word under `tag` says which other names it has."""
    if not isinstance(value, dict):
        raise Faulty("it is not an entry with names and values")
    if tag not in value:
        raise Faulty(f"{tag!r} is missing: one of {', '.join(shapes)}", tag)
    kind = value[tag]
    if not isinstance(kind, str) or kind not in shapes:
        raise Faulty(f"it is none of {', '.join(shapes)}", tag)
    return {tag: kind, **shapes[kind]({name: one for name, one in value.items() if name != tag})}


LAWS = {
    "normal": Record({"mu": number(), "sigma": number(above=0)}),
    "student_t": Record(
        {"nu": number(above=0), "scale": number(above=0)}, {"k": optional(whole(2))}
    ),
    "normal_mixture": Record(
        {"weights": many(number(above=0)), "means": many(number()), "sigmas": many(number(above=0))}
    ),
}


def law(value: object) -> dict[str, object]:
    return tagged(value, "type", LAWS)


def prior(value: object) -> dict[str, object]:
    """What is believed of an effect before the data: a Normal on the log ratio, or
    `{type: relative_lift, distribution: ...}` on the lift.
    """
    if isinstance(value, dict) and value.keys() & {"type", "distribution"}:
        held = Record({"distribution": law, "type": one_of("relative_lift")})(value)
        return {"on": "lift", **held["distribution"]}
    return {"on": None, "type": "normal", **LAWS["normal"](value)}


BINDING = Record(
    {"metric": text},
    MARGINS
    | {
        "decision_method": optional(METHOD),
        "sensitivity_methods": optional(many(METHOD), ()),
        "prior": optional(prior),
    },
)


def entry(value: object) -> dict[str, object]:
    """A metric in the plan: its name alone, or with what holds for it there."""
    return BINDING({"metric": value} if isinstance(value, str) else value)


def entries(value: object) -> tuple:
    return many(entry)(value if isinstance(value, list) else [value])


INFERENCE = Record(
    {"kind": one_of("always_valid", "asymptotic_mean")},
    {
        "registration": optional(anything),
        "triggered_registration": optional(anything),
        "expected_decision_sample_size": optional(whole(2)),
        "baseline_rate": optional(FRACTION),
        "adjustments": optional(pairs(anything), {}),
        "segments": optional(pairs(many(text, 1)), {}),
    },
)
PLAN = Record(
    {},
    {
        "alpha": optional(FRACTION, 0.05),
        "q": optional(FRACTION, 0.10),
        "view_multiplicity": optional(
            Record({"correction": one_of("bh", "bonferroni", "none")}, {"q": optional(FRACTION)})
        ),
        "alternative": optional(one_of("two-sided", "greater", "less"), "two-sided"),
        "primary": optional(entries),
        "secondaries": optional(many(entry)),
        "guardrails": optional(many(entry), ()),
        "inference": optional(INFERENCE),
        "compliance": optional(anything),
    },
)
PLACE = Record({"property": text}, {"source": optional(text)})
DESIGNS = {
    "encouragement": Record(
        {"uptake": Record({"fact": text}, {"window_days": optional(whole(1))})},
        {
            "one_sided": optional(flag, False),
            "exclusion_restriction": optional(Record({"justification": filled})),
        },
    ),
    "observational": Record({"covariates": many(PLACE, 1)}),
}


def design(value: object) -> dict[str, object]:
    """How arms came about, whose `mechanism` says which names it has."""
    if isinstance(value, dict) and value.get("mechanism") == "switchback":
        return value  # another reader takes it
    return tagged(value, "mechanism", DESIGNS)


EXPERIMENT = Record(
    {
        "name": text,
        "exposure": text,
        "unit": text,
        "start": instant,
        "plan": PLAN,
        "control_group": text,
    },
    {
        "description": optional(text),
        "trigger": optional(text),
        "cluster": optional(text),
        "intervention_grain": optional(one_of("unit", "cluster"), "unit"),
        "end": optional(instant),
        "observation_end": optional(instant),
        "n_pre_periods": optional(whole(0), 0),
        "allocation": optional(pairs(number(above=0))),
        "allocation_scheme": optional(
            one_of("independent", "blocked", "fixed_counts", "quota", "adaptive")
        ),
        "design": optional(design),
        "assignment_ledger": optional(Record({"sql": filled, "roles": pairs(text)})),
        "breakouts": optional(
            many(
                Record(
                    {"property": text},
                    {"source": optional(text), "skip_missing": optional(flag, False)},
                )
            ),
            (),
        ),
        "factors": optional(many(PLACE), ()),
        "day_boundary": optional(text, "UTC"),
    },
)
VALIDITY = Record(
    {}, {"valid_from": optional(text), "valid_to": optional(text), "changed_at": optional(text)}
)
SHAPES: dict[str, Shape] = {
    "fact_sources": Record(
        {
            "name": text,
            "sql": filled,
            "timestamp_column": text,
            "entities": many(text, 1),
            "facts": many(FACT),
        },
        {"properties": optional(many(PROPERTY), ()), "dims": optional(many(text), ())},
    ),
    "dim_sources": Record(
        {"name": text, "sql": filled, "entity": text, "properties": many(PROPERTY, 1)},
        {"validity": optional(VALIDITY)},
    ),
    "exposures": Record(
        {"name": text},
        {
            "description": optional(text),
            "sql": optional(filled),
            "fact": optional(text),
            "filters": optional(many(FILTER), ()),
        },
    ),
    "metrics": metric,
    "experiments": EXPERIMENT,
}


# SQL

# Functions that lock, write, wait or change a session, which a query can call.
ACTING = frozenset(
    """pg_advisory_lock pg_advisory_lock_shared pg_advisory_unlock pg_advisory_unlock_all
    pg_advisory_unlock_shared pg_advisory_xact_lock pg_advisory_xact_lock_shared
    pg_try_advisory_lock pg_try_advisory_lock_shared pg_try_advisory_xact_lock
    pg_try_advisory_xact_lock_shared get_lock release_lock release_all_locks is_free_lock
    is_used_lock lo_export lo_import lo_create lo_creat lo_unlink lowrite lo_put lo_from_bytea
    lo_truncate lo_truncate64 load_file write_csv write_parquet write_json pg_read_file
    pg_read_binary_file pg_ls_dir pg_stat_file system xp_cmdshell pg_terminate_backend
    pg_cancel_backend pg_reload_conf pg_promote pg_rotate_logfile pg_notify dblink dblink_exec
    dblink_send_query dblink_connect dblink_disconnect set_config setval nextval sleep pg_sleep
    pg_sleep_for pg_sleep_until benchmark system$cancel_query system$abort_session system$wait
    master_pos_wait wait_for_executed_gtid_set""".split()
)
# The obvious ways to secrets, settings and raw files, and to text run as a query. No list is whole:
# read_csv, which a source may need, reads any file. The connection's own rights are what protects.
READING = frozenset(
    """duckdb_secrets which_secret duckdb_settings current_setting getenv read_text read_blob
    read_json_objects read_json_objects_auto read_ndjson_objects sniff_csv glob query query_table
    json_execute_serialized_sql readfile pg_ls_logdir pg_ls_waldir pg_ls_tmpdir pg_hba_file_rules
    query_to_xml query_to_xml_and_xmlschema cursor_to_xml external_query""".split()
)
LOCKING = frozenset(
    """HOLDLOCK PAGLOCK READCOMMITTEDLOCK ROWLOCK TABLOCK REPEATABLEREAD SERIALIZABLE TABLOCKX
    UPDLOCK XLOCK""".split()
)


def unsafe(sql: str, dialect: object) -> str | None:
    """Why this is not one query that changes nothing, or names an obvious way to secrets. The parser
    is that of the dialect that will run it: a name or a class of SQLGlot; None where no warehouse is
    known yet. What the query can read is what the connection may read.
    """
    import sqlglot  # it comes with Ibis, and only definitions need it
    from sqlglot import exp

    if isinstance(dialect, str) and dialect not in sqlglot.Dialect.classes:
        return f"{dialect!r} is no SQL dialect that it can be checked in"
    try:
        found = sqlglot.parse(sql, dialect=dialect)
    except sqlglot.errors.SqlglotError as fault:
        return f"it cannot be parsed: {str(fault).splitlines()[0]}"
    if len(found) != 1 or found[0] is None:
        return "it is not one query"
    query = found[0]
    if not isinstance(query, exp.Query):
        return f"{type(query).__name__} is no query"
    writes = (exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter)
    writes += (exp.Command, exp.Transaction, exp.Commit, exp.Rollback, exp.Set, exp.Into, exp.Lock)
    if (clause := query.find(*writes)) is not None:
        return f"{type(clause).__name__} writes or locks"
    for hint in query.find_all(exp.WithTableHint):
        if any(one.name.upper() in LOCKING for one in hint.expressions):
            return "a table hint locks"
    for call in query.find_all(exp.Func):
        name = (call.name if isinstance(call, exp.Anonymous) else call.sql_name()).lower()
        if name in ACTING:
            return f"{name}() does more than read"
        if name in READING:
            return f"{name}() can read secrets, settings or raw files"
    return None


def shaped(items: Iterable[Item], faults: Faults) -> list[dict[str, object]]:
    """The items of a section, each in the shape of it; the rest are faults."""
    found = []
    for item in items:
        try:
            held = SHAPES[item.section](item.values)
        except Faulty as fault:
            faults.add(item.file, within(item.place, fault), fault.reason)
        else:
            found.append({**held, "item": item})
    return found
