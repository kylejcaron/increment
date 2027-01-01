"""Rows of any kind as a dataframe, as lines of text or as a table in a notebook: attributes become
columns.
"""

from collections.abc import Iterable, Sequence
from dataclasses import fields, is_dataclass
from datetime import date as Date
from datetime import datetime
from html import escape
from importlib.util import find_spec
from itertools import chain
from textwrap import wrap
from typing import TYPE_CHECKING, get_args

import narwhals as nw

from increment.errors import check_choice, refuse, removed

BACKENDS = ("polars", "pandas", "pyarrow")
KINDS = {str: nw.String, float: nw.Float64, int: nw.Int64, bool: nw.Boolean, Date: nw.Date}
KINDS |= {datetime: nw.Datetime("us", "UTC")}
WIDE = 100  # characters of a line that a reader need not scroll for
# marimo draws a cell without any space of its own, and breaks 2.4e-07 at its hyphen.
CELL = "padding:.2em 1em .2em 0;text-align:left;white-space:nowrap"
SCALED = {  # what every effect of a table is, said once under it
    "lift": "effects are lifts, relative to control",
    "diff": "effects are differences, in the metric's units",
    "own": "effects are statistics of your own",
}
Table = list[list[str]]  # cells by line, the names of the columns first
Piece = str | Table  # of what is shown: a line of text, or a table


def library(backend: str | None) -> str:
    """The library to make a table in: `backend`, or else the first there is."""
    if backend is not None:
        check_choice("backend", backend, BACKENDS)
    there = [name for name in BACKENDS if find_spec(name)]
    if backend in there or (backend is None and there):
        return backend or there[0]
    route = f"pip install {backend or BACKENDS[0]}"
    route += "".join(f" or backend={name!r}" for name in there)
    reason = "it is not installed" if backend else f"none of {', '.join(BACKENDS)} is installed"
    refuse("invalid_option", field="backend", value=backend, route=route, reason=reason)


def as_frame(
    rows: Sequence[object], names: Sequence[str], backend: str | None, of: type | None = None
) -> object:
    """Attributes of rows, each a dataclass, as the columns of a dataframe; in the first library
    there is when `backend` is None. `of` is that dataclass, or named tuple, for when there may be
    no row.
    """
    backend = library(backend)
    columns = {name: [getattr(row, name, None) for row in rows] for name in names}
    of = of or (type(rows[0]) if rows else None)
    if is_dataclass(of):
        declared = {one.name: one.type for one in fields(of)}
    else:
        declared = getattr(of, "__annotations__", {})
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


def as_text(rows: Sequence[object], names: Sequence[str]) -> Table:
    """Attributes of rows as text for people, the names first; no column of reasons without one."""
    if all(getattr(row, "reason", None) is None for row in rows):
        names = [name for name in names if name != "reason"]
    return [list(names), *([cell_text(name, getattr(row, name)) for name in names] for row in rows)]


def as_told(rows: Sequence[object], names: Sequence[str]) -> list[Piece]:
    """`as_text`, with the scale and the confidence that every row shares in a line below it."""
    said = []
    for name, words in (("scale", SCALED.__getitem__), ("confidence", _level)):
        held = {getattr(row, name, None) for row in rows} - {None}
        if len(held) == 1:
            names = [one for one in names if one != name]
            said.append(words(held.pop()))
    return [as_text(rows, names), *(["; ".join(said)] if said else [])]


def _level(confidence: float) -> str:
    """A confidence in words, never rounded up to 100%."""
    share = 100.0 * confidence
    digits = next((n for n in range(4, 17) if float(f"{share:.{n}g}") < 100.0), 17)
    return f"{share:.{digits}g}% intervals"


class Printed:
    """An answer that is printed as text at a prompt, and in a notebook as the same tables and lines."""

    __slots__ = ()

    def _parts(self) -> Iterable[Piece]:
        """What is shown, from top to bottom; "" is an empty line."""
        raise NotImplementedError

    def __repr__(self) -> str:
        lines = ([part] if isinstance(part, str) else aligned(part) for part in self._parts())
        return "\n".join(chain.from_iterable(lines))

    def _repr_html_(self) -> str:
        return as_html(self._parts())


def as_html(parts: Iterable[Piece]) -> str:
    """Tables, and lines of text that a notebook wraps to its width."""
    found = []
    for part in parts:
        if isinstance(part, str):
            found.append(f"<p>{escape(part)}</p>" if part else "<br>")
        else:
            found.append(_html_table(part))
    return "".join(found)


def _html_table(table: Table) -> str:
    head, *body = (
        "".join(f'<{tag} style="{CELL}">{escape(cell)}</{tag}>' for cell in line)
        for tag, line in zip(["th"] + ["td"] * (len(table) - 1), table, strict=True)
    )
    rows = "".join(f"<tr>{line}</tr>" for line in body)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def as_call(name: str, texts: Sequence[str]) -> str:
    """`name(one, another)` on lines that need no scrolling, broken between its parts."""
    begin, lines = f"{name}(", [""]
    for text in [*(f"{one}," for one in texts[:-1]), f"{texts[-1]})"]:
        joined = f"{lines[-1]} {text}".lstrip()
        if len(begin) + len(joined) <= WIDE:
            lines[-1] = joined
        else:  # one part may itself be longer than a line
            lines += wrap(text, WIDE - len(begin), break_on_hyphens=False)
    return begin + f"\n{' ' * len(begin)}".join(filter(None, lines))


def aligned(cells: Sequence[Sequence[str]]) -> list[str]:
    """Lines of text whose columns line up."""
    widths = [max(map(len, column)) for column in zip(*cells, strict=True)]
    return ["  ".join(map(str.ljust, line, widths)).rstrip() for line in cells]


def cell_text(name: str, value: object) -> str:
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


if not TYPE_CHECKING:
    __getattr__ = removed(__name__)
