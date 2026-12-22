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
from ._ossie_spec import CATALOG_TYPES, VERSION, as_written, split_name, unquote, written_key
from ._ossie_sql import (
    Aggregate,
    FieldRef,
    UnsupportedExpression,
    parse_field,
    parse_metric,
    parse_table,
    parser_installed,
)
from .models import Identifier, Location, ValueType

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")

_VALUE_TYPES = get_args(ValueType.__value__)

# Errors in a metric that a setting of its dataset prevents.
_SETTINGS_CODES = frozenset({"ossie_row_key_required"})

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


@dataclass(frozen=True, slots=True)
class _MetricEntry:
    label: str
    value: _Metric
    place: _Place
    dataset: _DatasetEntry | None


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
    labels = {entry.label.upper(): entry.label for entries in names.values() for entry in entries}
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


def resolve_import(block: object, declared_in: Document) -> Declarations:
    """Read the metrics that an import block uses, and the sources they need."""
    settings = _read_block(block, declared_in)
    place = _Place(declared_in, ("import",))
    if settings.dialect is not None:
        raise place.at("dialect").error(
            "ossie_unsupported_metric",
            "Reading ANSI_SQL expressions is not supported. Remove dialect and use metrics that"
            " have portable sql.",
        )
    for name, dataset in settings.datasets.items():
        if dataset.row_counts is not None:
            raise place.at("datasets", name, "row_counts").error(
                "ossie_unsupported_metric",
                "Counts that name no table are not supported. Remove row_counts and use metrics"
                " that count the row key.",
            )
    if not parser_installed():
        raise place.error(
            "ossie_extra_missing",
            "Reading an Ossie file needs a SQL parser. Install increment-metrics[ossie].",
        )
    document, model = _read_model(_ossie_path(settings, declared_in), place.at("ossie"))
    return _Importer(settings, place, model, document).run()


class _Importer:
    def __init__(
        self, block: _ImportBlock, place: _Place, model: _Model, document: Document
    ) -> None:
        self._block = block
        self._place = place
        self._declared = Declarations({}, {}, {}, {})
        self._problems: dict[tuple[str, Path, int, int, str], list[str]] = {}
        self._settings_failed = False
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
                configured.append(self._configure(name, settings))
        self._settings_failed = bool(self._problems)
        use = self._block.use
        entries = use.items() if isinstance(use, dict) else enumerate(use)
        for key, written in entries:
            with self._collect(written):
                rename = key if isinstance(key, str) else None
                self._import_metric(written, self._place.at("use", key), rename)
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
            if metrics and self._settings_failed and exc.code in _SETTINGS_CODES:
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

    def _import_metric(self, written: str, place: _Place, rename: str | None) -> None:
        key = tuple(map(written_key, split_name(written) or (written,)))
        metric = _find(self._metrics, key, written, "metric", place)
        sql = metric.value.expression.sql
        at = metric.place.at("expression")
        if sql is None:
            raise _no_portable_sql(at)
        at = at.at("sql")
        try:
            parsed = parse_metric(sql)
        except UnsupportedExpression as exc:
            raise _unsupported_metric(at, str(exc)) from exc
        if not isinstance(parsed, Aggregate):
            raise _unsupported_metric(at, "formulas are not supported")
        measure = self._measure(parsed, metric, at)
        if rename is None:
            rename = unquote(metric.value.name)[0]
            place = metric.place.at("name")
        self._declare(self._declared.measures, rename, measure, place)

    def _measure(
        self, aggregate: Aggregate, metric: _MetricEntry, place: _Place
    ) -> dict[str, object]:
        dataset, column = metric.dataset, None
        if aggregate.field is not None:
            dataset, column = self._resolve(aggregate.field, dataset, place)
        elif dataset is None:
            raise _unsupported_metric(place, "it counts rows but names no table")
        self._import_source(dataset)
        _check_time(metric, dataset)
        if aggregate.kind == "sum":
            return {"source": dataset.label, "sum": column}
        if aggregate.kind == "count_field" and column != dataset.row_key:
            raise _unsupported_metric(
                place, f"a count needs the row key {dataset.row_key!r}, not {column!r}"
            )
        return {"source": dataset.label, "count_rows": True}

    def _resolve(
        self, ref: FieldRef, scope: _DatasetEntry | None, place: _Place
    ) -> tuple[_DatasetEntry, str]:
        """Return the dataset and the physical column behind a reference in a metric."""
        if scope is None:
            if ref.dataset is None:
                raise _unsupported_metric(place, f"{ref.name!r} names no dataset")
            key = (written_key(ref.dataset),)
            dataset = _find(self._datasets, key, ref.dataset, "dataset", place)
        elif ref.physical and ("SOURCE",) not in scope.fields:
            return scope, _column(ref.name, place)
        elif ref.dataset is not None:
            raise _unsupported_metric(
                place,
                f"{ref.dataset}.{ref.name} is not a field of dataset {scope.label!r}; a dataset"
                " metric names its fields alone",
            )
        else:
            dataset = scope
        written = as_written(ref.name, quoted=ref.quoted)
        return dataset, _field_column(_named_field(dataset, written, place))

    def _import_source(self, dataset: _DatasetEntry) -> None:
        if dataset.row_key is not None:
            return
        settings = dataset.settings
        place = dataset.settings_place or self._place
        source: dict[str, object] = {"table": _table(dataset)}
        row_key = source["row_key"] = _row_key(dataset, place)
        source["entities"] = {
            entity: _field_column(_named_field(dataset, name, place.at("entities", entity)))
            for entity, name in settings.entities.items()
        }
        if settings.time is not None:
            source["time"] = _field_column(_named_field(dataset, settings.time, place.at("time")))
        dimensions: dict[str, object] = {}
        for name, dtype in settings.dimensions.items():
            at = place.at("dimensions", name)
            entry = _named_field(dataset, name, at)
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
            dimension = {"column": _field_column(entry), "type": dtype}
            self._declare(dimensions, entry.label, dimension, at)
        source["dimensions"] = dimensions
        self._declare(self._declared.sources, dataset.label, source, dataset.place.at("name"))
        dataset.row_key = row_key

    def _declare(self, section: dict[str, object], name: str, value: object, place: _Place) -> None:
        """Add a declaration whose name the catalog accepts and nothing else uses."""
        operands = (self._declared.measures, self._declared.metrics)
        is_operand = any(section is names for names in operands)
        code = "ossie_name_conflict"
        route = "Rename it with a map in use" if is_operand else "Rename it in the Ossie file"
        if any(name in names for names in (operands if is_operand else (section,))):
            reason = "is imported twice"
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


def _check_time(metric: _MetricEntry, dataset: _DatasetEntry) -> None:
    """Refuse a metric that dbt dates by another field than the dataset's time."""
    time = dataset.settings.time
    if time is None:
        return
    key = "agg_time_dimension"
    dates = list(_dbt_values(metric.value.nonportable_extensions, metric.place, key))
    is_default = not dates
    if is_default:
        extensions = dataset.value.nonportable_extensions
        dates = list(_dbt_values(extensions, dataset.place, "defaults", key))
    for date, place in dates:
        if isinstance(date, str) and written_key(date) == written_key(time):
            continue
        # Other values are not printed, because nested aliases can expand them without limit.
        shown = repr(date) if isinstance(date, str) else "a value that is not a field name"
        subject, route = repr(metric.label), "Remove"
        if is_default:
            subject = f"metrics of {dataset.label!r} without their own date"
            if isinstance(date, str):
                route = f"Set time to {shown}, or remove"
        raise place.error(
            "ossie_time_conflict",
            f"dbt dates {subject} by {shown}, but the time of {dataset.label!r} is {time!r}."
            f" {route} the metric from use and declare a source with the other time and a measure"
            " on it in the metrics file.",
        )


def _unsupported_metric(place: _Place, reason: str) -> CatalogError:
    return place.error(
        "ossie_unsupported_metric",
        f"{reason}. Remove it from use, or define it in the metrics file from sums and counts.",
    )


def _no_portable_sql(place: _Place) -> CatalogError:
    return place.error(
        "ossie_dialect_required",
        "This expression has no portable sql. Add sql to it in the Ossie file.",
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


def _field_column(entry: _FieldEntry) -> str:
    place = entry.place.at("expression")
    sql = entry.value.expression.sql
    if sql is None:
        raise _no_portable_sql(place)
    column = parse_field(sql)
    if column is None:
        raise place.at("sql").error(
            "ossie_unsupported_source",
            f"Field {entry.label!r} is computed as {sql!r}. Compute it in the table or a view, and"
            " point the field at that column.",
        )
    return _column(column, place.at("sql"))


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


def _row_key(dataset: _DatasetEntry, settings: _Place) -> str:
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
    given = None if chosen is None else _field_column(_named_field(dataset, chosen, at))
    if declared:
        column = _field_column(_named_field(dataset, declared[0], place.at(0)))
        if given is not None and given != column:
            raise at.error(
                "invalid_definition",
                f"Ossie already declares the primary key {declared[0]!r}. Remove row_key.",
            )
        return column
    if given is None:
        raise dataset.place.at("name").error(
            "ossie_row_key_required",
            f"Dataset {dataset.label!r} declares no primary key. Name its unique, non-null field:"
            f" datasets: {{{dataset.label}: {{row_key: <field>}}}}",
        )
    return given
