"""Write shared metrics as an Ossie model without opening a connection."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal

import yaml

from ._export_error import ExportError
from ._ossie_spec import OSSIE_TYPES, RESERVED, VALUE_FUNCTIONS, VERSION, name_key
from .formula import Binary, Formula, Literal, Negation, Reference, references
from .models import Catalog, Condition, FormulaMetric, Scalar, ValueType

__all__ = ["OssieExportError", "export_ossie"]

_OPERATORS = {"eq": "=", "ne": "<>", "lt": "<", "le": "<=", "gt": ">", "ge": ">=", "in": "IN"}


class OssieExportError(ExportError):
    """A selected definition cannot be written in Ossie without changing its meaning."""

    product = "Ossie"
    target = "ossie"


class _Dumper(yaml.SafeDumper):
    """Quote the strings that any YAML version reads as another type."""


# PyYAML reads these as strings, but YAML 1.1 has y and n, and YAML 1.2 has 1e3 and 0o17.
_Dumper.add_implicit_resolver(
    "tag:yaml.org,2002:other",
    re.compile(r"(?:[yYnN]|0o[0-7]+|[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?)$"),
    list("yYnN-+.0123456789"),
)


def _unsupported(metric: str, requirement: str) -> OssieExportError:
    return OssieExportError("ossie.unsupported_metric", metric, requirement)


def _number(value: int | float) -> str:
    """Write a number with all its digits and no exponent."""
    if isinstance(value, int):
        return str(value)
    text = format(Decimal(repr(value)), "f")
    return text if "." in text else f"{text}.0"


def _literal(value: Scalar, dtype: ValueType) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int | float):
        return _number(value)
    text = "'" + value.replace("'", "''") + "'"
    return f"DATE {text}" if dtype == "date" else text


def _condition(condition: Condition, dtype: ValueType) -> str:
    value = condition.value
    if isinstance(value, tuple):
        operand = "(" + ", ".join(_literal(item, dtype) for item in value) + ")"
    else:
        operand = _literal(value, dtype)
    return f"{condition.dimension} {_OPERATORS[condition.op]} {operand}"


def _expand(node: Formula, catalog: Catalog, metric: str) -> Formula:
    """Replace each formula that a formula refers to with its arithmetic."""
    match node:
        case Reference(name) if name not in catalog.measures:
            definition = catalog.metrics[name]
            if not isinstance(definition, FormulaMetric):
                raise _unsupported(
                    metric,
                    f"{name!r} is a per-unit mean or a conversion, and Ossie cannot restrict a"
                    " measure to an eligible population. Leave it out of the selection.",
                )
            return _expand(definition.formula, catalog, metric)
        case Negation(operand):
            return Negation(_expand(operand, catalog, metric))
        case Binary(operator, left, right):
            return Binary(operator, _expand(left, catalog, metric), _expand(right, catalog, metric))
        case _:
            return node


def _arithmetic(node: Formula, catalog: Catalog) -> str:
    def operand(child: Formula) -> str:
        text = _arithmetic(child, catalog)
        return f"({text})" if isinstance(child, Negation | Binary) else text

    match node:
        case Literal(value):
            return _number(value)
        case Reference(name):
            return f"AGG({catalog.measures[name].source}.{name})"
        case Negation(child):
            return f"-{operand(child)}"
        case Binary("/", left, right):
            return f"{operand(left)} / NULLIF({_arithmetic(right, catalog)}, 0)"
        case Binary(operator, left, right):
            return f"{operand(left)} {operator} {operand(right)}"


def _measure(name: str, catalog: Catalog, metric: str) -> str:
    measure = catalog.measures[name]
    source = catalog.sources[measure.source]
    # A field may share the summed column's name, so the column is written as source.column.
    total = f"SUM(source.{measure.sum})" if measure.sum is not None else f"COUNT({source.row_key})"
    if measure.filter is not None:
        conditions = []
        for condition in catalog.filters[measure.filter].conditions:
            if "." in condition.dimension:
                raise _unsupported(
                    metric,
                    f"{name!r} has a filter on the joined dimension {condition.dimension!r}. Add"
                    f" the column to the table of {measure.source!r}, and filter on that.",
                )
            dtype = source.dimensions[condition.dimension].type
            if dtype == "timestamp":
                raise _unsupported(
                    metric,
                    f"{name!r} has a filter on the timestamp {condition.dimension!r}, whose time"
                    " zone the catalog does not record. Filter on a date dimension.",
                )
            conditions.append(_condition(condition, dtype))
        total += f" FILTER (WHERE {' AND '.join(conditions)})"
    return f"COALESCE({total}, 0)" if measure.sum is not None else total


def _check_names(
    names: Iterable[tuple[str, str]], scope: str, route: str, *, in_sql: bool = True
) -> None:
    """Refuse names that Ossie reads as something else, or cannot tell apart, in one scope.

    Each name comes with a metric that needs it; `in_sql` says whether expressions use the names.
    """
    seen: dict[str, str] = {}
    for name, metric in names:
        key = name_key(name)
        problem = None
        if key in RESERVED:
            problem = f"{name!r}, among {scope}, is a reserved word in Ossie."
        elif in_sql and key in VALUE_FUNCTIONS:
            problem = f"{name!r}, among {scope}, is also a SQL function, and engines may call it."
        elif key in seen:
            problem = f"{seen[key]!r} and {name!r}, among {scope}, are the same name to Ossie."
        if problem is not None:
            raise OssieExportError("ossie.name_collision", metric, f"{problem} {route}")
        seen[key] = name


def _field(name: str, column: str, dtype: ValueType | None, *, is_time: bool) -> dict[str, object]:
    field: dict[str, object] = {"name": name, "expression": {"sql": column}}
    if dtype is not None and dtype in OSSIE_TYPES:
        field["datatype"] = OSSIE_TYPES[dtype]
    if is_time or dtype in ("date", "timestamp"):
        field["dimension"] = {"is_time": True}
    elif dtype is not None:
        field["dimension"] = {}
    return field


def _dataset(name: str, catalog: Catalog, users: Mapping[str, str]) -> dict[str, object]:
    """Write a source with the measures in `users`, each given with a metric that needs it."""
    source = catalog.sources[name]
    metric = next(iter(users.values()))
    keys = dict.fromkeys([source.row_key, *source.entities.values()])
    if source.time is not None:
        keys[source.time] = None
    columns = dict.fromkeys(keys, metric)
    for dimension in source.dimensions.values():
        columns.setdefault(dimension.column, metric)
    for measure, user in users.items():
        if (column := catalog.measures[measure].sum) is not None:
            columns.setdefault(column, user)
    _check_names(
        columns.items(),
        f"the columns of {source.table!r}",
        "Use a view that gives the column another name.",
    )
    fields = {column: column for column in keys}
    for field, dimension in source.dimensions.items():
        if fields.setdefault(field, dimension.column) != dimension.column:
            raise OssieExportError(
                "ossie.name_collision",
                metric,
                f"The dimension {field!r} of {name!r} has the name of another column that Ossie"
                " needs as a field. Rename the dimension.",
            )
    for field in fields:
        if name_key(field) == "SOURCE":
            raise OssieExportError(
                "ossie.name_collision",
                metric,
                f"{name!r} has a field named {field!r}, which changes the columns that Ossie sums."
                " Rename the dimension, or use a view that gives the column another name.",
            )
    _check_names(
        [*((field, metric) for field in fields), *users.items()],
        f"the fields and measures of {name!r}",
        "Rename it in the catalog.",
    )
    return {
        "name": name,
        "source": source.table,
        "primary_key": [source.row_key],
        "fields": [
            _field(
                field,
                column,
                dimension.type if (dimension := source.dimensions.get(field)) else None,
                is_time=field == source.time,
            )
            for field, column in fields.items()
        ],
        "metrics": [
            {"name": measure, "expression": {"sql": _measure(measure, catalog, user)}}
            for measure, user in users.items()
        ],
    }


def export_ossie(catalog: Catalog, *, name: str, metrics: Sequence[str]) -> str:
    """Return an Ossie model, called ``name``, of the selected formula metrics.

    Each selected metric becomes a model metric, with the formulas it refers to
    written out. The measures it needs become metrics of their datasets. Entity
    names, joined tables and populations are not written. Before querying, the
    data owner must establish complete coverage and non-null, unique row keys
    for the same snapshot; Ossie's ``primary_key`` does not enforce them.
    """
    if isinstance(metrics, str) or not metrics:
        raise OssieExportError(
            "ossie.invalid_selection", None, "Pass a nonempty sequence of metric names."
        )
    if not name:
        raise OssieExportError("ossie.invalid_selection", None, "Pass a nonempty model name.")
    formulas: dict[str, Formula] = {}
    for metric in metrics:
        if metric not in catalog.metrics:
            raise OssieExportError(
                "ossie.unknown_metric", metric, "Select a metric declared in the catalog."
            )
        formulas[metric] = _expand(Reference(metric), catalog, metric)
    users: dict[str, str] = {}
    for metric, formula in formulas.items():
        measures = set(references(formula))
        if not measures:
            raise _unsupported(metric, "Its formula has no measure. Leave it out of the selection.")
        for measure in measures:
            users.setdefault(measure, metric)
    by_source: dict[str, dict[str, str]] = defaultdict(dict)
    for measure, definition in catalog.measures.items():
        if measure in users:
            by_source[definition.source][measure] = users[measure]
    sources = [source for source in catalog.sources if source in by_source]
    for source in sources:
        table = catalog.sources[source].table
        *_, schema, _ = ["", *table.split(".")]
        if name_key(schema) == name_key(name):
            raise OssieExportError(
                "ossie.name_collision",
                next(iter(by_source[source].values())),
                f"The table {table!r} is in a schema with the name of the model, and an engine may"
                f" read it as a dataset of the model. Pass another name than {name!r}.",
            )
    route = "Rename it in the catalog."
    _check_names(
        ((source, next(iter(by_source[source].values()))) for source in sources),
        "the sources",
        route,
    )
    _check_names(
        ((metric, metric) for metric in formulas), "the selected metrics", route, in_sql=False
    )
    document = {
        "version": VERSION,
        "name": name,
        "datasets": [_dataset(source, catalog, by_source[source]) for source in sources],
        "metrics": [
            {"name": metric, "expression": {"sql": _arithmetic(formula, catalog)}}
            for metric, formula in formulas.items()
        ],
    }
    return yaml.dump(document, Dumper=_Dumper, sort_keys=False)
