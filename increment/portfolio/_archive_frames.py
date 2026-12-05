"""Read a table of archive records as one mapping of non-null cells per row."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

from increment._frame_validation import eager_frame, require_eager_frame
from increment.errors import MODEL_FIELD_REFUSALS, refuse

# pandas' missing values, matched by type name so this module never imports pandas.
_MISSING_TYPES = frozenset({"NaTType", "NAType"})
# Polars and pyarrow fill a struct's absent keys with None while pandas keeps each
# mapping as written, so a nested column would read differently per backend.
_NESTED = "a column holding one value per cell"
_MICROSECONDS = "a time in whole microseconds"


def frame_rows(
    frame: object, *, method: str, columns: Sequence[str], required: Sequence[str]
) -> tuple[dict[str, object], ...]:
    """Check a table's kind and columns, then return each row's non-null cells by column."""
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
        {
            name: _value(cell, method, position, row.get("experiment_id"), name)
            for name, cell in row.items()
            if not _is_null(cell)
        }
        for position, row in enumerate(table.rows(named=True))
    )


def row_model(method: str, position: int, experiment_id: object) -> str:
    """Name a table row in a refusal, with its experiment ID when it has a usable one."""
    if isinstance(experiment_id, str) and experiment_id:
        return f"{method}[row {position}, {experiment_id!r}]"
    return f"{method}[row {position}]"


def _is_null(cell: object) -> bool:
    return (
        cell is None
        or (isinstance(cell, float) and math.isnan(cell))
        or type(cell).__name__ in _MISSING_TYPES
    )


def _value(cell: object, method: str, position: int, experiment_id: object, name: str) -> object:
    """Read a pandas timestamp as its datetime and an integral float as its integer.

    pandas stores an integer column holding a missing value as floats. A timestamp finer
    than a microsecond has no datetime, so it refuses rather than lose its last digits.
    """
    convert = getattr(cell, "to_pydatetime", None)
    if isinstance(cell, datetime) and callable(convert):
        if getattr(cell, "nanosecond", 0):
            refuse(
                MODEL_FIELD_REFUSALS["model.field.range"],
                model=row_model(method, position, experiment_id),
                field=name,
                value=cell,
                constraint=_MICROSECONDS,
            )
        return convert()
    if isinstance(cell, float) and math.isfinite(cell) and cell.is_integer():
        return int(cell)
    return cell
