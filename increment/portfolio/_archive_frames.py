"""Read a table of archive records as one mapping of non-null cells per row; check its times."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

import narwhals as nw

from increment._frame_validation import eager_frame, require_eager_frame
from increment.errors import (
    MODEL_FIELD_REFUSALS,
    CodedError,
    InvalidRequestError,
    RefusalSpec,
    refuse,
)

# pandas' missing values, matched by type name so this module never imports pandas.
_MISSING_TYPES = frozenset({"NaTType", "NAType"})
# Polars and pyarrow fill a struct's absent keys with None while pandas keeps each
# mapping as written, so a nested column would read differently per backend.
_NESTED = "a column holding one value per cell"
_MICROSECONDS = "a time in whole microseconds"
_LISTED_ROWS = 10  # refusing rows a message names; its context keeps every one

MISSING_ENTRY = RefusalSpec(
    "portfolio.archive.missing_entry",
    InvalidRequestError,
    template="The experiment archive has no {kind} {name!r}; {action}.",
    # The public method refused; from a table, the row.
    keys=frozenset({"model"}),
)
DUPLICATE_ENTRY = RefusalSpec(
    "portfolio.archive.duplicate_entry",
    InvalidRequestError,
    template="Found an existing {kind} {name!r}; {action}.",
)


@dataclass(frozen=True, slots=True)
class FrameRow:
    """A row's non-null cells, and each of its times finer than a microsecond as ISO text."""

    cells: dict[str, object]
    finer_times: tuple[tuple[str, str], ...]


def frame_rows(
    frame: object, *, method: str, columns: Sequence[str], required: Sequence[str]
) -> tuple[FrameRow, ...]:
    """Check a table's kind and columns, then read each row."""
    require_eager_frame(frame, constructor=method)
    table = eager_frame(frame)
    names = table.columns
    for name in names:
        if name not in columns:
            refuse(MODEL_FIELD_REFUSALS["model.field.unknown"], model=method, field=name)
    for name in required:
        if name not in names:
            refuse(MODEL_FIELD_REFUSALS["model.field.missing"], model=method, field=name)
    for name, dtype in table.schema.items():
        if dtype.is_nested():
            refuse(
                MODEL_FIELD_REFUSALS["model.field.type"],
                model=method,
                field=name,
                value=str(dtype),
                constraint=_NESTED,
            )
    return tuple(
        _row(row, nanoseconds)
        for row, nanoseconds in zip(table.rows(named=True), _nanoseconds(table), strict=True)
    )


def check_rows(
    method: str,
    rows: Sequence[FrameRow],
    check: Callable[[str, FrameRow, Collection[str]], None],
    *,
    kept: str,
) -> None:
    """Run ``check`` on every row, then refuse once if any row refused.

    ``check`` receives the row's name for refusals, the row, and the experiment IDs of
    earlier rows that refused, so a repeat of one can refuse too. The refusal is the
    first refusing row's code and context plus ``rows``: each refusing row's
    ``position``, ``experiment_id`` (None when unusable), ``code`` and ``field``, in
    table order. ``kept`` names what the import would have done, as in "registered".
    """
    first: CodedError | None = None
    refused: list[dict[str, object]] = []
    refused_ids: set[str] = set()
    for position, row in enumerate(rows):
        experiment_id = row.cells.get("experiment_id")
        usable = experiment_id if isinstance(experiment_id, str) and experiment_id else None
        try:
            check(row_model(method, position, experiment_id), row, refused_ids)
        except CodedError as error:
            first = first or error
            refused.append(
                {
                    "position": position,
                    "experiment_id": usable,
                    "code": error.code,
                    "field": error.context.get("field"),
                }
            )
            if usable is not None:
                refused_ids.add(usable)
    if first is not None:
        context = {**first.context, "rows": refused}
        raise type(first)(
            _listing(first, refused, kept), code=first.code, context=context
        ) from first


def _listing(first: CodedError, refused: Sequence[dict[str, object]], kept: str) -> str:
    """The first row's message, then each refusing row when there are several."""
    if len(refused) == 1:
        return str(first)
    named = []
    for row in refused[:_LISTED_ROWS]:
        label = f"row {row['position']}"
        if row["experiment_id"] is not None:
            label += f", {row['experiment_id']!r}"
        column = "" if row["field"] is None else f" in column {row['field']}"
        named.append(f"{label}: {row['code']}{column}")
    more = len(refused) - _LISTED_ROWS
    if more > 0:
        named.append(f"and {more} more, all listed in the error's context['rows']")
    return (
        f"{first} {len(refused)} rows refused; nothing was {kept}. "
        f"Correct each before importing the table again: {'; '.join(named)}."
    )


def require_aware(model: str, field: str, value: object) -> None:
    """Refuse a value that is not a datetime with a time zone; every archive time has one."""
    if not isinstance(value, datetime) or value.utcoffset() is None:
        refuse(
            MODEL_FIELD_REFUSALS["model.field.type"],
            model=model,
            field=field,
            value=value,
            constraint="a timezone-aware datetime",
        )


def require_row_times(row: FrameRow, model: str, times: Collection[str]) -> None:
    """Refuse a time column's cell finer than a microsecond, which no datetime can hold.

    A time with no zone is told so before it is told to round. Only ``times`` are
    checked: another column's time is the wrong type, which the row's own check reports.
    """
    finer = [(name, text) for name, text in row.finer_times if name in times]
    for name, _ in finer:
        require_aware(model, name, row.cells[name])
    for name, text in finer:
        refuse(
            MODEL_FIELD_REFUSALS["model.field.range"],
            model=model,
            field=name,
            value=text,
            constraint=_MICROSECONDS,
        )


def row_model(method: str, position: int, experiment_id: object) -> str:
    """Name a table row in a refusal, with its experiment ID when it has a usable one."""
    if isinstance(experiment_id, str) and experiment_id:
        return f"{method}[row {position}, {experiment_id!r}]"
    return f"{method}[row {position}]"


def _nanoseconds(table: nw.DataFrame) -> list[dict[str, int]]:
    """Each row's nanoseconds past the microsecond, by datetime column.

    Read from the column because Polars yields its cells already cut to microseconds.
    """
    times = [name for name, dtype in table.schema.items() if dtype == nw.Datetime]
    if not times:
        return [{}] * len(table)
    remainders = table.select(nw.col(name).dt.nanosecond().fill_null(0) for name in times)
    # The remainder is taken in Python: pandas' pyarrow-backed columns do not implement ``%``.
    return [
        {name: int(value) % 1000 for name, value in row.items()}
        for row in remainders.rows(named=True)
    ]


def _row(row: dict[str, object], nanoseconds: dict[str, int]) -> FrameRow:
    cells: dict[str, object] = {}
    finer: list[tuple[str, str]] = []
    for name, cell in row.items():
        if _is_null(cell):
            continue
        # A pandas timestamp in an object column carries its own nanoseconds.
        extra = nanoseconds.get(name, getattr(cell, "nanosecond", 0))
        if isinstance(cell, datetime) and extra:
            text = datetime.isoformat(cell, timespec="microseconds")
            # The microsecond digits end at index 26, ahead of any zone offset.
            finer.append((name, f"{text[:26]}{extra:03d}{text[26:]}"))
        cells[name] = _value(cell)
    return FrameRow(cells, tuple(finer))


def _is_null(cell: object) -> bool:
    return (
        cell is None
        or (isinstance(cell, (float, Decimal)) and math.isnan(cell))
        or type(cell).__name__ in _MISSING_TYPES
    )


def _value(cell: object) -> object:
    """Read a pandas timestamp as its datetime, a decimal as a number and an integral
    float or decimal as its integer.

    pandas stores an integer column holding a missing value as floats, and warehouses
    return sums and averages as decimals.
    """
    convert = getattr(cell, "to_pydatetime", None)
    if isinstance(cell, datetime) and callable(convert):
        return convert(warn=False)
    if isinstance(cell, (float, Decimal)) and math.isfinite(cell) and cell == int(cell):
        return int(cell)
    return float(cell) if isinstance(cell, Decimal) else cell
