"""Rows of any kind as a dataframe or as lines of text: attributes become columns."""

from collections.abc import Iterable, Sequence
from dataclasses import fields
from datetime import date as Date
from datetime import datetime
from importlib.util import find_spec
from typing import get_args

import narwhals as nw

from incr.errors import check_choice

BACKENDS = ("polars", "pandas", "pyarrow")
KINDS = {str: nw.String, float: nw.Float64, int: nw.Int64, bool: nw.Boolean, Date: nw.Date}
KINDS |= {datetime: nw.Datetime("us", "UTC")}


def as_frame(
    rows: Sequence[object], names: Sequence[str], backend: str | None, of: type | None = None
) -> object:
    """Attributes of rows, each a dataclass, as the columns of a dataframe; in the first library
    there is when `backend` is None. `of` is that dataclass, for when there may be no row.
    """
    backend = backend or next(filter(find_spec, BACKENDS))
    check_choice("backend", backend, BACKENDS)
    columns = {name: [getattr(row, name, None) for row in rows] for name in names}
    of = of or (type(rows[0]) if rows else None)
    declared = {one.name: one.type for one in fields(of)} if of else {}
    kinds = {name: _kind(declared.get(name), values) for name, values in columns.items()}
    columns = {
        name: [None if one is None else str(one) for one in values]
        if kinds[name] is str
        else values
        for name, values in columns.items()
    }
    # pandas holds a null in a column of whole numbers or booleans only untyped: left as built.
    typed = [
        nw.col(name).cast(KINDS[kind])
        for name, kind in kinds.items()
        if backend != "pandas" or kind not in (int, bool) or None not in columns[name]
    ]
    return nw.from_dict(columns, backend=backend).with_columns(typed).to_native()


def _kind(declared: object, values: Iterable[object]) -> type:
    """What a column holds: the one type its field declares, else that of its values. Numbers of
    several kinds are floats; any other mix has no one kind, so its values are shown as text.
    """
    kinds = {*(get_args(declared) or [declared])} & KINDS.keys()
    held = kinds if len(kinds) == 1 else {type(one) for one in values if one is not None}
    if len(held) == 1:
        return held.pop()
    return float if held <= {int, float, bool} else str


def as_text(rows: Sequence[object], names: Sequence[str]) -> list[list[str]]:
    """Attributes of rows as text for people, the names first."""
    return [list(names), *([_text(name, getattr(row, name)) for name in names] for row in rows)]


def aligned(cells: Sequence[Sequence[str]]) -> list[str]:
    """Lines of text whose columns line up."""
    widths = [max(map(len, column)) for column in zip(*cells, strict=True)]
    return ["  ".join(map(str.ljust, line, widths)).rstrip() for line in cells]


def _text(name: str, value: object) -> str:
    """A cell for people: four decimals, fewer for a large number, or three digits where decimals
    would hide a small one or a huge one would fill the line.
    """
    if value is None:
        return "null"
    if not isinstance(value, float):
        return str(value)
    if name == "confidence":
        return f"{value:.4g}"
    size = abs(value)
    if name == "p_value" or 0 < size < 0.0005 or size >= 1e15:
        return f"{value:.3g}"
    return f"{value:.{4 if size < 1e4 else 1 if size < 1e6 else 0}f}"
