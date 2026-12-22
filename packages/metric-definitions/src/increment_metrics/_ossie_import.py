"""Turn an import block and its Ossie document into catalog declarations."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from difflib import get_close_matches
from keyword import iskeyword
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    ValidationError,
    model_validator,
)

from ._document import CatalogError, Document, read_document
from ._ossie_spec import (
    CATALOG_TYPES,
    VALUE_FUNCTIONS,
    VERSION,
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
from .models import FilterValue, Identifier, Location, ValueType

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")

_VALUE_TYPES = get_args(ValueType.__value__)

type _Text = Annotated[str, Field(min_length=1)]


class Declarations(NamedTuple):
    """Raw catalog sections produced by an import."""

    sources: dict[str, object]
    filters: dict[str, object]
    measures: dict[str, object]
    metrics: dict[str, object]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


# In the import block, each description completes "Write <key> as".
class _DatasetSettings(_Strict):
    entities: dict[Identifier, str] = Field(
        default={}, description="a mapping from entity names, which are identifiers, to fields"
    )
    time: str | None = Field(default=None, description="one field name")
    row_counts: list[str] | None = Field(default=None, description="a list of metric names")
    row_key: str | None = Field(default=None, description="one field name")
    dimensions: dict[str, ValueType] = Field(
        default={}, description=f"a mapping from fields to {', '.join(_VALUE_TYPES)}"
    )


class _ImportBlock(_Strict):
    ossie: _Text = Field(description="a path relative to this file")
    use: Annotated[
        Annotated[dict[str, str], Tag("map")] | Annotated[list[str], Tag("list")],
        Discriminator(lambda value: "map" if isinstance(value, dict) else "list"),
    ] = Field(description="a list of metric names, or a map from new names to metric names")
    dialect: Literal["ANSI_SQL"] | None = Field(default=None, description="ANSI_SQL")
    datasets: dict[str, _DatasetSettings] = Field(
        default={}, description="a mapping from dataset names to mappings of settings"
    )


class _DialectExpression(_Strict):
    dialect: _Text
    expression: _Text


class _Expression(_Strict):
    sql: _Text | None = None
    nonportable_dialects: list[_DialectExpression] | None = None

    @model_validator(mode="after")
    def _has_text(self) -> _Expression:
        if self.sql is None and not self.nonportable_dialects:
            raise ValueError("Give the expression sql or nonportable_dialects.")
        return self


class _Extension(_Strict):
    vendor_name: _Text
    data: dict[str, object]


class _Described(_Strict):
    # Fields typed object are carried by Ossie without changing any result.
    description: object = None
    ai_context: object = None
    nonportable_extensions: list[_Extension] = []


class _Field(_Described):
    name: _Text
    expression: _Expression
    datatype: (
        Literal[
            "String",
            "Integer",
            "Decimal",
            "Float",
            "Boolean",
            "Date",
            "Time",
            "DateTime",
            "DateTimeTz",
            "Opaque",
        ]
        | None
    ) = None
    dimension: object = None
    label: object = None
    display_name: object = None
    extended_metadata: object = None


class _Metric(_Described):
    name: _Text
    expression: _Expression
    datatype: object = None
    display_name: object = None
    extended_metadata: object = None


class _Table(_Strict):
    kind: Literal["table"]
    identifier: Annotated[list[_Text], Field(min_length=1)]


class _Dataset(_Described):
    name: _Text
    source: Annotated[
        Annotated[_Text, Tag("text")] | Annotated[_Table, Tag("table")],
        Discriminator(lambda value: "text" if isinstance(value, str) else "table"),
    ]
    primary_key: Annotated[list[str], Field(min_length=1)] = []
    unique_keys: object = None
    fields: list[_Field] = []
    metrics: list[_Metric] = []


class _Model(_Described):
    version: str
    name: _Text
    datasets: Annotated[list[_Dataset], Field(min_length=1)]
    relationships: object = None
    metrics: list[_Metric] = []


class _Place(NamedTuple):
    """A value in one of the two files."""

    document: Document
    location: Location

    def at(self, *path: str | int) -> _Place:
        return _Place(self.document, (*self.location, *path))

    def error(self, code: str, detail: str) -> CatalogError:
        return self.document.error(self.location, code, detail)


class _MissingEntryError(CatalogError):
    """A metric needs a setting, and its dataset has no entry under datasets."""

    def __init__(self, error: CatalogError) -> None:
        super().__init__(error.code, error.path, error.line, error.column, error.detail)


type _Names[T] = dict[tuple[str, ...], list[T]]


@dataclass(frozen=True, slots=True)
class _FieldEntry:
    label: str
    value: _Field
    place: _Place


@dataclass(slots=True)
class _DatasetEntry:
    label: str
    value: _Dataset
    place: _Place
    fields: _Names[_FieldEntry]
    settings: _DatasetSettings = field(default_factory=_DatasetSettings)
    settings_place: _Place | None = None
    row_key: str | None = None  # The column, once the source is declared.
    dimensions: dict[str, dict[str, str]] = field(default_factory=dict)  # Shared with the source.


@dataclass(frozen=True, slots=True)
class _MetricEntry:
    label: str
    value: _Metric
    place: _Place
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
    place: _Place  # The expression's.
    table: _DatasetEntry | None = None  # What a count that names no table counts.
    user: _MetricEntry | None = None  # The metric that refers to this one.
    in_formula: bool = False  # Whether the used metric has arithmetic.


@dataclass(frozen=True, slots=True)
class _RowCount:
    """A metric listed under the dataset whose rows it counts."""

    written: str
    dataset: _DatasetEntry
    place: _Place


type _Entry = _FieldEntry | _DatasetEntry | _MetricEntry


def _index[T: _Entry](entries: Iterable[tuple[tuple[str, ...], T]]) -> _Names[T]:
    names: _Names[T] = {}
    for key, entry in entries:
        names.setdefault(key, []).append(entry)
    return names


def _find[T: _Entry](
    names: _Names[T], key: tuple[str, ...], written: str, kind: str, place: _Place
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
    entries = [entry for entries in names.values() for entry in entries]
    if any(entry.label == written and "." in unquote(entry.value.name)[0] for entry in entries):
        raise place.error(
            "ossie_unknown_name",
            f"The name of the {kind} {written!r} contains a dot, which separates a dataset from"
            " its metric. Rename it in the Ossie model.",
        )
    labels = {entry.label.upper(): entry.label for entry in entries}
    close = [repr(labels[name]) for name in get_close_matches(written.upper(), labels)]
    route = f"Did you mean {' or '.join(close)}?" if close else "Use a name from the Ossie file."
    raise place.error("ossie_unknown_name", f"No {kind} is named {written!r}. {route}")


def _read_block(block: object, declared_in: Document) -> _ImportBlock:
    try:
        return _ImportBlock.model_validate(block)
    except ValidationError as exc:
        error = exc.errors(include_url=False)[0]
        location = path = error["loc"]
        fields = _ImportBlock.model_fields
        if path[:1] == ("datasets",) and len(path) > 2:
            path, fields = path[2:], _DatasetSettings.model_fields
        key = str(path[0]) if path else "import"
        if not path:
            detail = "Write import as a mapping with ossie and use."
        elif key not in fields:
            detail = f"{key!r} is not a setting here. Use {', '.join(fields)}."
        else:
            detail = f"Write {key} as {fields[key].description}."
            if error["type"] != "model_type":
                detail = f"{error['msg'].rstrip('.')}. {detail}"
        raise declared_in.error(("import", *location), "invalid_definition", detail) from exc


def _ossie_path(block: _ImportBlock, declared_in: Document) -> Path:
    if "\0" in block.ossie:
        raise declared_in.error(
            ("import", "ossie"),
            "ossie_invalid_document",
            f"{block.ossie!r} cannot be a file name. Give a path relative to this file.",
        )
    return declared_in.path.parent / block.ossie


def _read_model(path: Path, place: _Place) -> tuple[Document, _Model]:
    try:
        document = read_document(path, aliases=True)
    except OSError as exc:
        raise place.error(
            "ossie_invalid_document",
            f"Cannot read {str(path)!r}: {exc.strerror}. Give the path of a readable file, relative to"
            " this one, or generate the Ossie file again.",
        ) from exc
    except CatalogError as exc:
        detail = f"{exc.detail.rstrip('.')}. Correct the file, or generate it again."
        raise CatalogError(
            "ossie_invalid_document", exc.path, exc.line, exc.column, detail
        ) from exc
    data = document.data
    version = data.get("version") if isinstance(data, dict) else None
    if isinstance(version, str | int | float) and version != VERSION:
        raise document.error(
            ("version",),
            "ossie_unsupported_version",
            f"Ossie version {version} is not supported. Generate the file again with a"
            f" converter that writes {VERSION}.",
        )
    try:
        return document, _Model.model_validate(data)
    except ValidationError as exc:
        error = exc.errors(include_url=False)[0]
        location = error["loc"]
        detail = error["msg"].rstrip(".")
        if error["type"] == "model_type":
            detail = f"Use a mapping for {location[-1] if location else 'the document'}"
        elif error["type"] in ("missing", "extra_forbidden"):
            detail = f"{location[-1]}: {detail}"
        # The validation error holds the input, whose text nested aliases can expand without limit.
        raise document.error(
            location, "ossie_invalid_document", f"{detail}. Correct it to follow Ossie {VERSION}."
        ) from None


def imported_file(block: object, declared_in: Document) -> Path:
    """Return the path of the Ossie file that an import block names."""
    return _ossie_path(_read_block(block, declared_in), declared_in)


def resolve_import(block: object, declared_in: Document) -> tuple[Declarations, dict[str, str]]:
    """Read the metrics that an import block uses, and the sources they need.

    Also return, for each dataset that is not imported, how to import it.
    """
    settings = _read_block(block, declared_in)
    place = _Place(declared_in, ("import",))
    if not parser_installed():
        raise place.error(
            "ossie_extra_missing",
            "Reading an Ossie file needs a SQL parser. Install increment-metrics[ossie].",
        )
    document, model = _read_model(_ossie_path(settings, declared_in), place.at("ossie"))
    importer = _Importer(settings, place, model, document)
    return importer.run(), importer.unimported()


class _Importer:
    def __init__(
        self, block: _ImportBlock, place: _Place, model: _Model, document: Document
    ) -> None:
        self._block = block
        self._place = place
        self._settings_file = place.document.path.name
        self._declared = Declarations({}, {}, {}, {})
        self._problems: dict[tuple[str, Path, int, int, str], list[str]] = {}
        self._settings_failed = False
        self._row_counts: dict[tuple[str, ...], _RowCount] = {}
        root = _Place(document, ())
        datasets: list[tuple[tuple[str, ...], _DatasetEntry]] = []
        metrics: list[tuple[tuple[str, ...], _MetricEntry]] = []
        for i, metric in enumerate(model.metrics):
            entry = _MetricEntry(unquote(metric.name)[0], metric, root.at("metrics", i), None)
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
                label = f"{dataset.label}.{unquote(metric.name)[0]}"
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

    def unimported(self) -> dict[str, str]:
        """Return how to import each dataset that is not a source, by name."""
        return {
            dataset.label: f"{dataset.label!r} is an Ossie dataset that is not imported. Add it under"
            f" import.datasets: {{{dataset.label}: {{entities: {{<entity>: <field>}}}}}}"
            for datasets in self._datasets.values()
            for dataset in datasets
            if dataset.row_key is None
        }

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

    def _import_metric(self, written: str, place: _Place, rename: str | None) -> None:
        key = _metric_key(written)
        metric = _find(self._metrics, key, written, "metric", place)
        if rename is None:
            name, place = unquote(metric.value.name)[0], metric.place.at("name")
        else:
            name = rename
        expression, at = self._parse(metric)
        listed = self._row_counts.get(key)
        table = _row_count_table(expression, metric, listed, at, self._settings_file)
        in_formula = not isinstance(expression, Aggregate | MetricRef)
        tree = self._operands(expression, _Reading(metric, at, table, in_formula=in_formula))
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

    def _declare_measure(self, name: str, operand: _Operand, place: _Place) -> None:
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

    def _sql(self, expression: _Expression, place: _Place) -> tuple[str, _Place]:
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

    def _parse(self, metric: _MetricEntry) -> tuple[Expression, _Place]:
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
                in_formula = reading.in_formula or not isinstance(expression, Aggregate | MetricRef)
                inner = _Reading(target, place, user=reading.metric, in_formula=in_formula)
                return self._operands(expression, inner)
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
        if reading.user is None:
            _check_time(metric, dataset, in_formula=reading.in_formula)
        else:
            subject = repr(metric.label)
            _check_time(metric, dataset, in_formula=reading.in_formula, subject=subject)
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
        dtype = _condition_type(condition, entry, dataset, place, self._settings_file)
        dimension: dict[str, str] = {"column": column, "type": dtype}
        existing = dataset.dimensions.get(entry.label)
        if existing is None:
            self._declare(dataset.dimensions, entry.label, dimension, entry.place.at("name"))
        elif existing != dimension:
            if existing["column"] == dimension["column"]:
                reason = f"compared both as {existing['type']} and as {dtype}"
                raise _type_required(dataset, entry, place, reason, self._settings_file)
            raise entry.place.at("name").error(
                "ossie_name_conflict",
                f"Dataset {dataset.label!r} has two fields named {entry.label!r}, one of them"
                " quoted. Rename one in the Ossie file.",
            )
        return entry.label, condition.op, condition.value

    def _resolve(
        self, ref: FieldRef, scope: _DatasetEntry | None, place: _Place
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

    def _declare[T](self, section: dict[str, T], name: str, value: T, place: _Place) -> None:
        """Add a declaration whose name the catalog accepts and nothing else uses."""
        operands = (self._declared.measures, self._declared.metrics)
        is_operand = any(section is names for names in operands)
        code = "ossie_name_conflict"
        route = "Rename it with a map in use" if is_operand else "Rename it in the Ossie file"
        if any(name in names for names in (operands if is_operand else (section,))):
            reason = "is imported twice"
            if is_operand:
                reason += ", as a metric or as an operand of one"
            route = f"Remove one, or {route[0].lower()}{route[1:]}"
        elif is_operand and iskeyword(name):
            reason = "is reserved in formulas"
        elif not _IDENTIFIER.fullmatch(name):
            reason = "is not a catalog name; use ASCII letters, digits and underscores"
            if not is_operand:
                code = "ossie_unsupported_source"
        else:
            section[name] = value
            return
        raise place.error(code, f"{name!r} {reason}. {route}.")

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

    def _row_key(self, dataset: _DatasetEntry, settings: _Place) -> str:
        """Return the one column that identifies a row."""
        declared = dataset.value.primary_key
        place = dataset.place.at("primary_key")
        if len(declared) > 1:
            raise place.error(
                "ossie_unsupported_source",
                f"Dataset {dataset.label!r} has a key of {len(declared)} fields. Add a single key"
                " column to the table, and declare it as the primary key.",
            )
        chosen = dataset.settings.row_key
        at = settings.at("row_key")
        given = None if chosen is None else self._field_column(_named_field(dataset, chosen, at))
        if declared:
            column = self._field_column(_named_field(dataset, declared[0], place.at(0)))
            if given is not None and given != column:
                raise at.error(
                    "invalid_definition",
                    f"Ossie already declares the primary key {declared[0]!r}. Remove row_key.",
                )
            return column
        if given is None:
            error = dataset.place.at("name").error(
                "ossie_row_key_required",
                f"Dataset {dataset.label!r} declares no primary key. In {self._settings_file}, name"
                f" its unique, non-null field: datasets: {{{dataset.label}: {{row_key: <field>}}}}",
            )
            raise _missing_setting(error, dataset)
        return given


def _missing_setting(error: CatalogError, dataset: _DatasetEntry) -> CatalogError:
    return error if dataset.settings_place is not None else _MissingEntryError(error)


def _metric_key(written: str) -> tuple[str, ...]:
    return tuple(map(written_key, split_name(written) or (written,)))


def _row_count_table(
    expression: Expression,
    metric: _MetricEntry,
    listed: _RowCount | None,
    place: _Place,
    settings_file: str,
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
            f"{name!r} counts rows but names no table. In {settings_file}, add it to row_counts"
            f" under the dataset it counts: datasets: {{<dataset>: {{row_counts: [{name}]}}}}",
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


def _condition_type(
    condition: Condition,
    entry: _FieldEntry,
    dataset: _DatasetEntry,
    place: _Place,
    settings_file: str,
) -> ValueType:
    """Return the catalog type of a filtered field, which its value must match."""
    datatype, literal = entry.value.datatype, condition.literal
    declared = None
    if datatype is not None:
        declared = CATALOG_TYPES.get(datatype)
    else:
        key = written_key(entry.value.name)
        for name, dtype in dataset.settings.dimensions.items():
            if written_key(name) == key:
                declared = dtype
    if declared == "timestamp" or (declared is None and datatype is not None):
        raise _unsupported_metric(
            place, f"it filters by {entry.label!r}, whose type is {datatype or declared}"
        )
    if declared is None:
        if literal == "boolean" or (literal == "string" and condition.op in ("eq", "ne", "in")):
            return literal
        reason = f"compared with a {literal} but has no type"
        raise _type_required(dataset, entry, place, reason, settings_file)
    values = condition.value if isinstance(condition.value, tuple) else (condition.value,)
    if literal == declared or (
        declared == "integer" and literal == "number" and all(type(v) is int for v in values)
    ):
        return declared
    route = "or the value it is compared with"
    if declared == "date":
        if all(isinstance(v, str) and is_date(v) for v in values):
            return declared
        route = "or write each value as a date, such as DATE '2026-01-01'"
    raise place.error(
        "ossie_type_required",
        f"{entry.label!r} has type {datatype or declared}, but is compared with the {literal}"
        f" {', '.join(map(repr, values))}. Correct its type, {route}.",
    )


def _type_required(
    dataset: _DatasetEntry, entry: _FieldEntry, place: _Place, reason: str, settings_file: str
) -> CatalogError:
    types = ", ".join(dtype for dtype in _VALUE_TYPES if dtype != "timestamp")  # Never filtered.
    error = place.error(
        "ossie_type_required",
        f"{entry.label!r} is {reason}. In {settings_file}, add its type, one of {types}:"
        f" datasets: {{{dataset.label}: {{dimensions: {{{entry.label}: <type>}}}}}}",
    )
    return _missing_setting(error, dataset)


def _dbt_values(
    extensions: Iterable[_Extension], place: _Place, *path: str
) -> Iterator[tuple[object, _Place]]:
    """Yield each value that a DBT extension holds under `path`, with its place."""
    for i, extension in enumerate(extensions):
        value: object = extension.data if extension.vendor_name == "DBT" else None
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if value is not None:
            yield value, place.at("nonportable_extensions", i, "data", *path)


def _check_time(
    metric: _MetricEntry,
    dataset: _DatasetEntry,
    *,
    default: bool = True,
    in_formula: bool = False,
    subject: str = "this metric",
) -> None:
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
    is_default = default and not dates
    if is_default:
        extensions = dataset.value.nonportable_extensions
        dates = list(_dbt_values(extensions, dataset.place, "defaults", key))
    for date, place in dates:
        if isinstance(date, str) and written_key(date) == written_key(time):
            continue
        # Other values are not printed, because nested aliases can expand them without limit.
        shown = repr(date) if isinstance(date, str) else "a value that is not a field name"
        route = "Remove this metric"
        if is_default:
            subject = f"metrics of {dataset.label!r} without their own date"
            route = "Remove them"
            if isinstance(date, str):
                route = f"Set time to {shown}, or remove them"
                if in_formula:
                    route = (
                        f"Set time to {shown} only if Ossie's dbt converter printed no"
                        " AGG_TIME_DIMENSION_LOSS warning for them. Otherwise remove them"
                    )
        raise place.error(
            "ossie_time_conflict",
            f"dbt dates {subject} by {shown}, but the time of {dataset.label!r} is {time!r}."
            f" {route} from use and declare a source with the other time and a measure"
            " on it in the metrics file.",
        )


def _unsupported_metric(place: _Place, reason: str) -> CatalogError:
    return place.error(
        "ossie_unsupported_metric",
        f"{reason}. Remove it from use, or define it in the metrics file from sums and counts.",
    )


def _named_field(dataset: _DatasetEntry, written: str, place: _Place) -> _FieldEntry:
    kind = f"field in {dataset.label!r}"
    return _find(dataset.fields, (written_key(written),), written, kind, place)


def _column(name: str, place: _Place) -> str:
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
    if isinstance(source, _Table):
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
