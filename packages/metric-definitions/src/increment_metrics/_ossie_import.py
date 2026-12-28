"""Turn an import block and its Ossie document into catalog declarations."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from difflib import get_close_matches
from keyword import iskeyword
from pathlib import Path
from typing import Annotated, Literal, NamedTuple

from pydantic import Discriminator, Tag, ValidationError

from ._document import CatalogError, Document
from ._ossie_document import (
    OssieDataset,
    OssieExpression,
    OssieExtension,
    OssieField,
    OssieMetric,
    OssieModel,
    OssieTable,
    Place,
    Strict,
    Text,
    first_problem,
    read_model,
)
from ._ossie_spec import (
    CATALOG_TYPES,
    VALUE_FUNCTIONS,
    as_written,
    name_key,
    split_name,
    unquote,
    written_key,
)
from ._ossie_sql import (
    Aggregate,
    Binary,
    Condition,
    Expression,
    FieldRef,
    MetricRef,
    Negation,
    Number,
    Tree,
    UnsupportedExpression,
    is_date,
    parse_field,
    parse_metric,
    parse_table,
    parser_installed,
)
from .models import FilterValue, Identifier, ValueType

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


class Declarations(NamedTuple):
    """Raw catalog sections produced by an import."""

    sources: dict[str, object]
    filters: dict[str, object]
    measures: dict[str, object]
    metrics: dict[str, object]


class _DatasetSettings(Strict):
    entities: dict[Identifier, str] = {}
    time: str | None = None
    row_counts: list[str] | None = None
    row_key: str | None = None
    dimensions: dict[str, ValueType] = {}


class _ImportBlock(Strict):
    ossie: Text
    use: Annotated[
        Annotated[dict[str, str], Tag("map")] | Annotated[list[str], Tag("list")],
        Discriminator(lambda value: "map" if isinstance(value, dict) else "list"),
    ]
    dialect: Literal["ANSI_SQL"] | None = None
    datasets: dict[str, _DatasetSettings] = {}


class _MissingEntryError(CatalogError):
    """A metric needs a setting, and its dataset has no entry under datasets."""

    def __init__(self, error: CatalogError) -> None:
        super().__init__(error.code, error.path, error.line, error.column, error.detail)


type _Names[T] = dict[tuple[str, ...], list[T]]


@dataclass(frozen=True, slots=True)
class _FieldEntry:
    label: str
    value: OssieField
    place: Place


@dataclass(slots=True)
class _DatasetEntry:
    label: str
    value: OssieDataset
    place: Place
    fields: _Names[_FieldEntry]
    settings: _DatasetSettings = field(default_factory=_DatasetSettings)
    settings_place: Place | None = None
    row_key: str | None = None  # The column, once the source is declared.
    dimensions: dict[str, dict[str, str]] = field(default_factory=dict)  # Shared with the source.


@dataclass(frozen=True, slots=True)
class _MetricEntry:
    label: str
    value: OssieMetric
    place: Place
    dataset: _DatasetEntry | None


@dataclass(frozen=True, slots=True)
class _Operand:
    """A measure without its name."""

    source: str
    column: str | None  # None counts rows.
    conditions: tuple[tuple[str, str, FilterValue], ...]


@dataclass(frozen=True, slots=True)
class _Reading:
    """A metric whose expression is being resolved."""

    metric: _MetricEntry
    place: Place  # The expression's.
    table: _DatasetEntry | None = None  # What a count that names no table counts.
    user: _MetricEntry | None = None  # The metric that refers to this one.


@dataclass(frozen=True, slots=True)
class _RowCount:
    """A metric listed under the dataset whose rows it counts."""

    written: str
    dataset: _DatasetEntry
    place: Place


type _Entry = _FieldEntry | _DatasetEntry | _MetricEntry


def _index[T: _Entry](entries: Iterable[tuple[tuple[str, ...], T]]) -> _Names[T]:
    names: _Names[T] = {}
    for key, entry in entries:
        names.setdefault(key, []).append(entry)
    return names


def _shown(entry: _Entry) -> str:
    """Return a name as the Ossie file writes it, with any quotes."""
    return entry.label if isinstance(entry, _MetricEntry) else entry.value.name


def _find[T: _Entry](
    names: _Names[T], key: tuple[str, ...], written: str, kind: str, place: Place
) -> T:
    """Return the one entry with this key, or report the name at `place`."""
    found = names.get(key, ())
    if len(found) == 1:
        return found[0]
    if found:
        duplicate = found[1].place.at("name")
        raise duplicate.error(
            "ossie_name_conflict",
            f"More than one {kind} is named {written!r}, because unquoted names ignore case."
            " Rename one in the Ossie file.",
        )
    shown = [_shown(entry) for entries in names.values() for entry in entries]
    known = {name.replace('"', "").upper(): name for name in shown}
    close = [known[name] for name in get_close_matches(written.upper(), known)]
    same = known.get(written.upper(), "")
    route = "Use a name from the Ossie file."
    if '"' in same:
        route = f"The Ossie file declares it with quotes. Write {same} in SQL, or '{same}' in YAML."
    elif close and written not in close:
        route = f"Did you mean {' or '.join(map(repr, close))}?"
    raise place.error("ossie_unknown_name", f"No {kind} is named {written!r}. {route}")


def _read_block(block: object, declared_in: Document) -> _ImportBlock:
    try:
        return _ImportBlock.model_validate(block)
    except ValidationError as exc:
        location, detail = first_problem(exc)
        raise declared_in.error(("import", *location), "invalid_definition", f"{detail}.") from exc


def _ossie_path(block: _ImportBlock, declared_in: Document) -> Path:
    if "\0" in block.ossie:
        raise declared_in.error(
            ("import", "ossie"),
            "ossie_invalid_document",
            f"{block.ossie!r} cannot be a file name. Give a path relative to this file.",
        )
    return declared_in.path.parent / block.ossie


def imported_file(block: object, declared_in: Document) -> Path:
    """Return the path of the Ossie file that an import block names."""
    return _ossie_path(_read_block(block, declared_in), declared_in)


def resolve_import(block: object, declared_in: Document) -> Declarations:
    """Read the metrics that an import block uses, and the sources they need."""
    settings = _read_block(block, declared_in)
    place = Place(declared_in, ("import",))
    if not parser_installed():
        raise place.error(
            "ossie_extra_missing",
            "Reading an Ossie file needs a SQL parser. Install increment-metrics[ossie].",
        )
    document, model = read_model(_ossie_path(settings, declared_in), place.at("ossie"))
    return _Importer(settings, place, model, document).run()


class _Importer:
    def __init__(
        self, block: _ImportBlock, place: Place, model: OssieModel, document: Document
    ) -> None:
        self._block = block
        self._place = place
        self._settings_file = place.document.path.name
        self._declared = Declarations({}, {}, {}, {})
        self._problems: dict[tuple[str, Path, int, int, str], list[str]] = {}
        self._settings_failed = False
        self._row_counts: dict[tuple[str, ...], _RowCount] = {}
        root = Place(document, ())
        datasets: list[tuple[tuple[str, ...], _DatasetEntry]] = []
        metrics: list[tuple[tuple[str, ...], _MetricEntry]] = []
        for i, metric in enumerate(model.metrics):
            entry = _MetricEntry(metric.name, metric, root.at("metrics", i), None)
            metrics.append(((written_key(metric.name),), entry))
        for i, value in enumerate(model.datasets):
            at = root.at("datasets", i)
            fields = _index(
                (
                    (written_key(f.name),),
                    _FieldEntry(unquote(f.name)[0], f, at.at("fields", j)),
                )
                for j, f in enumerate(value.fields)
            )
            dataset = _DatasetEntry(unquote(value.name)[0], value, at, fields)
            key = written_key(value.name)
            datasets.append(((key,), dataset))
            for j, metric in enumerate(value.metrics):
                label = f"{value.name}.{metric.name}"
                entry = _MetricEntry(label, metric, at.at("metrics", j), dataset)
                metrics.append(((key, written_key(metric.name)), entry))
        self._datasets = _index(datasets)
        self._metrics = _index(metrics)

    def run(self) -> Declarations:
        configured: list[_DatasetEntry] = []
        for name, settings in self._block.datasets.items():
            with self._collect():
                dataset = self._configure(name, settings)
                configured.append(dataset)
                for i, metric in enumerate(settings.row_counts or ()):
                    with self._collect():
                        place = self._place.at("datasets", name, "row_counts", i)
                        self._list_row_count(_RowCount(metric, dataset, place))
        self._settings_failed = bool(self._problems)
        use = self._block.use
        entries = list(use.items() if isinstance(use, dict) else enumerate(use))
        for key, written in entries:
            with self._collect(written):
                rename = key if isinstance(key, str) else None
                self._import_metric(written, self._place.at("use", key), rename)
        used = {_metric_key(written) for _, written in entries}
        for key, listed in self._row_counts.items():
            if key not in used:
                with self._collect():
                    raise listed.place.error(
                        "ossie_row_count_table",
                        f"{listed.written!r} is not in use. Add it to use, or remove it here.",
                    )
        for dataset in configured:
            with self._collect():
                self._import_source(dataset)
        if self._problems:
            raise self._combined_error()
        return self._declared

    @contextmanager
    def _collect(self, *metrics: str) -> Iterator[None]:
        """Record a failure, so that one load reports every entry to correct."""
        try:
            yield
        except CatalogError as exc:
            if metrics and self._settings_failed and isinstance(exc, _MissingEntryError):
                return  # The setting may be in the entry that already failed.
            problem = (exc.code, exc.path, exc.line, exc.column, exc.detail)
            self._problems.setdefault(problem, []).extend(metrics)

    def _combined_error(self) -> CatalogError:
        lines = []
        for (_, path, line, column, detail), metrics in self._problems.items():
            subject = f"Metric {', '.join(map(repr, metrics))}: " if metrics else ""
            lines.append((f"{path}:{line}:{column}: " if lines else "") + subject + detail)
        code, path, line, column, _ = next(iter(self._problems))
        return CatalogError(code, path, line, column, "\n".join(lines))

    def _configure(self, written: str, settings: _DatasetSettings) -> _DatasetEntry:
        place = self._place.at("datasets", written)
        dataset = _find(self._datasets, (written_key(written),), written, "dataset", place)
        if dataset.settings_place is not None:
            raise place.error(
                "ossie_name_conflict",
                f"Dataset {dataset.label!r} is configured twice. Combine the two entries.",
            )
        dataset.settings = settings
        dataset.settings_place = place
        return dataset

    def _list_row_count(self, listed: _RowCount) -> None:
        key = _metric_key(listed.written)
        _find(self._metrics, key, listed.written, "metric", listed.place)
        if key in self._row_counts:
            raise listed.place.error(
                "ossie_row_count_table",
                f"{listed.written!r} is already in the row_counts of"
                f" {self._row_counts[key].dataset.label!r}. Keep only the dataset it counts.",
            )
        self._row_counts[key] = listed

    def _import_metric(self, written: str, place: Place, rename: str | None) -> None:
        key = _metric_key(written)
        metric = _find(self._metrics, key, written, "metric", place)
        if rename is None:
            name, place = unquote(metric.value.name)[0], metric.place.at("name")
        else:
            name = rename
        expression, at = self._parse(metric)
        table = self._row_count_table(expression, metric, self._row_counts.get(key), at)
        tree = self._operands(expression, _Reading(metric, at, table))
        metrics = self._declared.metrics
        if isinstance(tree, _Operand):
            self._declare_measure(name, tree, place)
            return
        if isinstance(tree, Binary) and tree.operator == "/":
            left, right = tree.left, tree.right
            if isinstance(left, _Operand) and isinstance(right, _Operand):
                numerator, denominator = f"{name}_numerator", f"{name}_denominator"
                formula = {"formula": f"{numerator} / {denominator}"}
                self._declare(metrics, name, formula, place)
                self._declare_measure(numerator, left, place)
                self._declare_measure(denominator, right, place)
                return
        names: dict[_Operand, str] = {}
        text = _formula_text(tree, names, name)
        if not names:
            raise _unsupported_metric(at, "it has no SUM or COUNT")
        self._declare(metrics, name, {"formula": text}, place)
        for operand, operand_name in names.items():
            self._declare_measure(operand_name, operand, place)

    def _row_count_table(
        self, expression: Expression, metric: _MetricEntry, listed: _RowCount | None, place: Place
    ) -> _DatasetEntry | None:
        """Return the dataset that the metric's one table-less count counts, if it has one."""
        counts = 0 if metric.dataset is not None else _table_less_counts(expression)
        name = metric.value.name
        if counts > 1:
            raise place.error(
                "ossie_row_count_table",
                f"{name!r} has {counts} counts that name no table, and they may count different"
                " tables. Give each its own metric in the Ossie file, use those, and combine them"
                " under metrics with a formula such as order_count / session_count.",
            )
        if counts and listed is None:
            error = place.error(
                "ossie_row_count_table",
                f"{name!r} counts rows but names no table. In {self._settings_file}, add it to"
                " row_counts under the dataset it counts:"
                f" datasets: {{<dataset>: {{row_counts: [{name}]}}}}",
            )
            raise _MissingEntryError(error)  # Its dataset is unknown, so it may have no entry.
        if listed is None:
            return None
        if not counts:
            raise listed.place.error(
                "ossie_row_count_table",
                f"{listed.written!r} has no count that needs a table. Remove it from row_counts.",
            )
        return listed.dataset

    def _declare_measure(self, name: str, operand: _Operand, place: Place) -> None:
        measure: dict[str, object] = {"source": operand.source}
        if operand.column is None:
            measure["count_rows"] = True
        else:
            measure["sum"] = operand.column
        if operand.conditions:
            measure["filter"] = f"{name}_filter"
        self._declare(self._declared.measures, name, measure, place)
        if operand.conditions:
            # The name is unique because the measure's is.
            self._declared.filters[f"{name}_filter"] = {
                "source": operand.source,
                "conditions": [
                    {"dimension": dimension, "op": op, "value": value}
                    for dimension, op, value in operand.conditions
                ],
            }

    def _sql(self, expression: OssieExpression, place: Place) -> tuple[str, Place]:
        """Return the text to read from an expression, with its place."""
        place = place.at("expression")
        if expression.sql is not None:
            return expression.sql, place.at("sql")
        found = [
            (entry.expression, place.at("nonportable_dialects", i, "expression"))
            for i, entry in enumerate(expression.nonportable_dialects or ())
            if entry.dialect == "ANSI_SQL"
        ]
        if len(found) == 1:
            if self._block.dialect is not None:
                return found[0]
            raise place.error(
                "ossie_dialect_required",
                "This expression has only ANSI_SQL, whose meaning Ossie leaves open. If its names"
                " are Ossie fields and its / keeps fractions, add dialect: ANSI_SQL under import."
                " Otherwise add sql to it in the Ossie file.",
            )
        reason = "more than one ANSI_SQL entry" if found else "no ANSI_SQL entry"
        raise place.error(
            "ossie_dialect_required",
            f"This expression has no portable sql and {reason}. Add sql to it in the Ossie file.",
        )

    def _parse(self, metric: _MetricEntry) -> tuple[Expression, Place]:
        sql, place = self._sql(metric.value.expression, metric.place)
        try:
            return parse_metric(sql), place
        except UnsupportedExpression as exc:
            raise _unsupported_metric(place, str(exc)) from exc

    def _operands(self, node: Expression, reading: _Reading) -> Tree[_Operand]:
        """Resolve the aggregates in an expression, following references to dataset metrics."""
        match node:
            case Number():
                return node
            case Negation(operand):
                return Negation(self._operands(operand, reading))
            case Binary(operator, left, right):
                return Binary(
                    operator, self._operands(left, reading), self._operands(right, reading)
                )
            case MetricRef(dataset, name):
                written = f"{dataset}.{name}"
                if reading.metric.dataset is not None:
                    raise _unsupported_metric(
                        reading.place, f"AGG({written}) reads a measure of the dataset's source"
                    )
                key = (written_key(dataset), written_key(name))
                target = _find(self._metrics, key, written, "metric", reading.place)
                expression, place = self._parse(target)
                return self._operands(expression, _Reading(target, place, user=reading.metric))
            case Aggregate():
                return self._operand(node, reading)

    def _operand(self, aggregate: Aggregate, reading: _Reading) -> _Operand:
        metric, place = reading.metric, reading.place
        dataset, column = metric.dataset or reading.table, None
        if aggregate.field is not None:
            dataset, entry = self._resolve(aggregate.field, metric.dataset, place)
            if entry is None:
                column = _column(aggregate.field.name, place)
            else:
                column = self._field_column(entry)
        elif metric.dataset is None and aggregate.names_table:
            dataset, _ = self._resolve(aggregate.conditions[0].field, None, place)
        assert dataset is not None  # Without a table to count, the metric was refused.
        self._import_source(dataset)
        _check_time(metric, dataset)
        if reading.user is not None:
            _check_time(reading.user, dataset, default=False)
        if aggregate.kind == "count_field" and column != dataset.row_key:
            raise _unsupported_metric(
                place, f"a count needs the row key {dataset.row_key!r}, not {column!r}"
            )
        conditions = tuple(
            self._condition(condition, dataset, reading) for condition in aggregate.conditions
        )
        return _Operand(dataset.label, column if aggregate.kind == "sum" else None, conditions)

    def _condition(
        self, condition: Condition, dataset: _DatasetEntry, reading: _Reading
    ) -> tuple[str, str, FilterValue]:
        """Declare the dimension that a condition tests, and return the condition."""
        place = reading.place
        owner, entry = self._resolve(condition.field, reading.metric.dataset, place)
        if owner is not dataset:
            raise _unsupported_metric(
                place, f"it filters {dataset.label!r} by a field of {owner.label!r}"
            )
        if entry is None:
            raise _unsupported_metric(
                place, f"a condition needs a declared field, not source.{condition.field.name}"
            )
        column = self._field_column(entry)
        dtype = self._condition_type(condition, entry, dataset, place)
        dimension: dict[str, str] = {"column": column, "type": dtype}
        existing = dataset.dimensions.get(entry.label)
        if existing is None:
            self._declare(dataset.dimensions, entry.label, dimension, entry.place.at("name"))
        elif existing != dimension:
            if existing["column"] == dimension["column"]:
                reason = f"is compared both as {existing['type']} and as {dtype}"
                raise self._type_required(dataset, entry, place, reason)
            raise entry.place.at("name").error(
                "ossie_name_conflict",
                f"Dataset {dataset.label!r} has two fields named {entry.label!r}, one of them"
                " quoted. Rename one in the Ossie file.",
            )
        return entry.label, condition.op, condition.value

    def _condition_type(
        self, condition: Condition, entry: _FieldEntry, dataset: _DatasetEntry, place: Place
    ) -> ValueType:
        """Return the catalog type of a filtered field, which its value must match."""
        datatype, literal = entry.value.datatype, condition.literal
        if datatype is not None:
            declared = CATALOG_TYPES.get(datatype)
        else:
            given = {written_key(n): dtype for n, dtype in dataset.settings.dimensions.items()}
            declared = given.get(written_key(entry.value.name))
        if declared == "timestamp" or (declared is None and datatype is not None):
            raise _unsupported_metric(
                place, f"it filters by {entry.label!r}, whose type is {datatype or declared}"
            )
        if declared is None:
            if literal == "boolean" or (literal == "string" and condition.op in ("eq", "ne", "in")):
                return literal
            reason = f"is compared with a {literal} but has no type"
            raise self._type_required(dataset, entry, place, reason)
        values = condition.value if isinstance(condition.value, tuple) else (condition.value,)
        if (
            literal == declared
            or (declared == "integer" and all(type(v) is int for v in values))
            or (declared == "date" and all(isinstance(v, str) and is_date(v) for v in values))
        ):
            return declared
        shown = ", ".join(map(repr, values))
        reason = f"has type {datatype or declared}, but is compared with the {literal} {shown}"
        raise self._type_required(dataset, entry, place, reason)

    def _type_required(
        self, dataset: _DatasetEntry, entry: _FieldEntry, place: Place, reason: str
    ) -> CatalogError:
        error = place.error(
            "ossie_type_required",
            f"{entry.label!r} {reason}. Correct the value, such as DATE '2026-01-01' for a date, or"
            f" the type. If Ossie declares no type, set it in {self._settings_file}:"
            f" datasets: {{{dataset.label}: {{dimensions: {{{entry.label}: <type>}}}}}}",
        )
        return error if entry.value.datatype is not None else _missing_setting(error, dataset)

    def _resolve(
        self, ref: FieldRef, scope: _DatasetEntry | None, place: Place
    ) -> tuple[_DatasetEntry, _FieldEntry | None]:
        """Return the dataset and the field that a metric refers to, or None for a column."""
        if scope is None:
            if ref.dataset is None:
                raise _unsupported_metric(place, f"{ref.name!r} names no dataset")
            key = (written_key(ref.dataset),)
            dataset = _find(self._datasets, key, ref.dataset, "dataset", place)
        elif ref.physical and ("SOURCE",) not in scope.fields:
            return scope, None
        elif ref.dataset is not None:
            raise _unsupported_metric(
                place,
                f"{ref.dataset}.{ref.name} is not a field of dataset {scope.label!r}; a dataset"
                " metric names its fields alone",
            )
        elif ref.may_be_function:
            route = "Rename the field, and use its new name in this metric"
            if ("SOURCE",) not in scope.fields:
                route = f"To sum or count the table's column, write source.{ref.name}. {route}"
            raise _unsupported_metric(
                place, f"{ref.name!r} may be a SQL function instead of a field. {route}"
            )
        else:
            dataset = scope
        written = as_written(ref.name, quoted=ref.quoted)
        return dataset, _named_field(dataset, written, place)

    def _import_source(self, dataset: _DatasetEntry) -> None:
        if dataset.row_key is not None:
            return
        settings = dataset.settings
        place = dataset.settings_place or self._place
        source: dict[str, object] = {"table": _table(dataset)}
        row_key = source["row_key"] = self._row_key(dataset, place)
        source["entities"] = {
            entity: self._field_column(_named_field(dataset, name, place.at("entities", entity)))
            for entity, name in settings.entities.items()
        }
        if settings.time is not None:
            time = _named_field(dataset, settings.time, place.at("time"))
            source["time"] = self._field_column(time)
        dimensions: dict[str, dict[str, str]] = {}
        for name, dtype in settings.dimensions.items():
            at = place.at("dimensions", name)
            entry = _named_field(dataset, name, at)
            column = self._field_column(entry)
            datatype = entry.value.datatype
            declared = dtype if datatype is None else CATALOG_TYPES.get(datatype)
            if declared is None:
                raise at.error(
                    "ossie_unsupported_source",
                    f"Ossie declares {name!r} as {datatype}, which has no catalog type. Remove it"
                    " from dimensions.",
                )
            if declared != dtype:
                raise at.error(
                    "ossie_type_required",
                    f"Ossie declares {name!r} as {datatype}. Use {declared} here.",
                )
            dimension = {"column": column, "type": dtype}
            self._declare(dimensions, entry.label, dimension, at)
        source["dimensions"] = dataset.dimensions = dimensions
        self._declare(self._declared.sources, dataset.label, source, dataset.place.at("name"))
        dataset.row_key = row_key

    def _declare[T](self, section: dict[str, T], name: str, value: T, place: Place) -> None:
        """Add a declaration whose name the catalog accepts and nothing else uses."""
        operands = (self._declared.measures, self._declared.metrics)
        is_operand = any(section is names for names in operands)
        code = "ossie_name_conflict"
        if any(name in names for names in (operands if is_operand else (section,))):
            reason = "is imported twice, by itself or within a formula. Keep one, or rename it"
        elif is_operand and iskeyword(name):
            reason = "is reserved in formulas"
        elif not _IDENTIFIER.fullmatch(name):
            reason = "is not a catalog name; use ASCII letters, digits and underscores"
            if not is_operand:
                code = "ossie_unsupported_source"
        else:
            section[name] = value
            return
        raise place.error(
            code,
            f"{name!r} {reason}. Rename a metric with a map under use in {self._settings_file}, and"
            " anything else in the Ossie file.",
        )

    def _field_column(self, entry: _FieldEntry) -> str:
        sql, place = self._sql(entry.value.expression, entry.place)
        column = parse_field(sql)
        if column is None:
            if name_key(sql.strip()) in VALUE_FUNCTIONS:
                raise place.error(
                    "ossie_unsupported_source",
                    f"Field {entry.label!r} is {sql!r}, which may be a SQL function instead of a"
                    " column. If it is a column, rename it in a view and point the field at the new"
                    " name, or write it in double quotes in the Ossie file.",
                )
            raise place.error(
                "ossie_unsupported_source",
                f"Field {entry.label!r} is computed as {sql!r}. Compute it in the table or a view,"
                " and point the field at that column.",
            )
        return _column(column, place)

    def _row_key(self, dataset: _DatasetEntry, settings: Place) -> str:
        """Return the one column that identifies a row."""
        declared = dataset.value.primary_key
        place = dataset.place.at("primary_key")
        if len(declared) > 1:
            raise place.error(
                "ossie_unsupported_source",
                f"Dataset {dataset.label!r} has a key of {len(declared)} fields. Add a single key"
                " column to the table, and declare it as the primary key.",
            )
        keys = [(name, place.at(i)) for i, name in enumerate(declared)]
        at = settings.at("row_key")
        if dataset.settings.row_key is not None:
            keys.insert(0, (dataset.settings.row_key, at))
        columns = [self._field_column(_named_field(dataset, name, where)) for name, where in keys]
        if not columns:
            error = dataset.place.at("name").error(
                "ossie_row_key_required",
                f"Dataset {dataset.label!r} declares no primary key. In {self._settings_file}, name"
                f" its unique, non-null field: datasets: {{{dataset.label}: {{row_key: <field>}}}}",
            )
            raise _missing_setting(error, dataset)
        if columns[0] != columns[-1]:
            raise at.error(
                "invalid_definition",
                f"Ossie already declares the primary key {declared[0]!r}. Remove row_key.",
            )
        return columns[0]


def _missing_setting(error: CatalogError, dataset: _DatasetEntry) -> CatalogError:
    return error if dataset.settings_place is not None else _MissingEntryError(error)


def _metric_key(written: str) -> tuple[str, ...]:
    return tuple(map(written_key, split_name(written) or (written,)))


def _table_less_counts(expression: Expression) -> int:
    """Return how many aggregates in a model-level metric name no dataset."""
    count = 0
    pending = [expression]
    while pending:
        match pending.pop():
            case Aggregate(field=None, names_table=False):
                count += 1
            case Negation(operand):
                pending.append(operand)
            case Binary(_, left, right):
                pending += (left, right)
    return count


def _formula_text(tree: Tree[_Operand], names: dict[_Operand, str], metric: str) -> str:
    """Write a formula with every operation in parentheses, numbering new operands in `names`."""
    match tree:
        case Number(value):
            return repr(value)
        case Negation(operand):
            return f"(-{_formula_text(operand, names, metric)})"
        case Binary(operator, left, right):
            first = _formula_text(left, names, metric)
            return f"({first} {operator} {_formula_text(right, names, metric)})"
        case _Operand():
            return names.setdefault(tree, f"{metric}_{len(names) + 1}")


def _dbt_values(
    extensions: Iterable[OssieExtension], place: Place, *path: str
) -> Iterator[tuple[object, Place]]:
    """Yield each value that a DBT extension holds under `path`, with its place."""
    for i, extension in enumerate(extensions):
        value: object = extension.data if extension.vendor_name == "DBT" else None
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if value is not None:
            yield value, place.at("nonportable_extensions", i, "data", *path)


def _check_time(metric: _MetricEntry, dataset: _DatasetEntry, *, default: bool = True) -> None:
    """Refuse a metric that dbt dates by another field than the dataset's time.

    Without a date of its own, a metric uses the dataset's; `default` says whether to check it.
    A formula can also lack one because its parts have different dates, which only Ossie's dbt
    converter reports.
    """
    time = dataset.settings.time
    if time is None:
        return
    key = "agg_time_dimension"
    dates = list(_dbt_values(metric.value.nonportable_extensions, metric.place, key))
    if default and not dates:
        extensions = dataset.value.nonportable_extensions
        dates = list(_dbt_values(extensions, dataset.place, "defaults", key))
    for date, place in dates:
        if isinstance(date, str) and written_key(date) == written_key(time):
            continue
        # Other values are not printed, because nested aliases can expand them without limit.
        shown = repr(date) if isinstance(date, str) else "a value that is not a field name"
        raise place.error(
            "ossie_time_conflict",
            f"dbt's date here is {shown}, but the time of {dataset.label!r} is {time!r}. Set time to"
            " dbt's date only if that is the table's default and Ossie's dbt converter printed no"
            " AGG_TIME_DIMENSION_LOSS warning for this metric. Otherwise remove the metric from use,"
            " and declare a source with the other time and a measure on it in the metrics file.",
        )


def _unsupported_metric(place: Place, reason: str) -> CatalogError:
    return place.error(
        "ossie_unsupported_metric",
        f"{reason}. Remove it from use, or define it in the metrics file from sums and counts.",
    )


def _named_field(dataset: _DatasetEntry, written: str, place: Place) -> _FieldEntry:
    kind = f"field in {dataset.label!r}"
    return _find(dataset.fields, (written_key(written),), written, kind, place)


def _column(name: str, place: Place) -> str:
    if _IDENTIFIER.fullmatch(name):
        return name
    raise place.error(
        "ossie_unsupported_source",
        f"Column {name!r} is not a catalog name. Expose it under a name with only ASCII letters,"
        " digits and underscores, for example in a view.",
    )


def _table(dataset: _DatasetEntry) -> str:
    source = dataset.value.source
    place = dataset.place.at("source")
    if isinstance(source, OssieTable):
        names = source.identifier
    else:
        try:
            names = (parse_table(source) or "").split(".")
        except UnsupportedExpression:
            names = []
    if names and all(map(_IDENTIFIER.fullmatch, names)):
        return ".".join(names)
    raise place.error(
        "ossie_unsupported_source",
        f"The source of dataset {dataset.label!r} is not a table with a simple dotted name. Create"
        " a view with such a name and use it as the source.",
    )
