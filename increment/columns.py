"""One column of a table in memory, whichever library holds it: what it holds and its values.

Section numbers are those of docs/development/methods/plain.md.
"""

import math
import re
from collections.abc import Iterable, Sequence
from difflib import get_close_matches
from numbers import Number

import narwhals as nw
import numpy as np

from increment.design import in_order, label
from increment.errors import SHOWN, hidden, refuse
from increment.tables import BACKENDS

RESERVED = ("(unassigned)", "(mixed assignment)")  # what counts of units beside the arms go by
FLAGS = {"yes": 1, "no": 0, "true": 1, "false": 0, "y": 1, "n": 0}
# An amount whose commas stand between thousands. "12,50" and "€1.234" are none: without the comma
# or the sign they would read as another amount.
MONEY = re.compile(r"[-+]?[$£€¥]?\s?[-+]?(\d{1,3}(,\d{3})+|\d+)(\.\d{1,2})?\s?[$£€¥]?")


def behind(data: object) -> nw.DataFrame:
    """The table behind narwhals. It takes a pandas column in a zone of dateutil, such as tzlocal(),
    for no type at all; so that column is handed to it in Arrow's type, in the same zone, or in UTC
    where Arrow does not know that either, or is not installed.
    """
    frame = nw.from_native(data, eager_only=True)
    if not frame.implementation.is_pandas():
        return frame
    native = frame.to_native()
    zoned = [name for name, kind in native.dtypes.items() if getattr(kind, "tz", None)]
    unread = [name for name in zoned if frame[name].dtype == nw.Unknown]
    if not unread:
        return frame
    import pandas as pd

    readable = {}
    for name in unread:
        times = native[name]
        try:
            import pyarrow as pa  # which pandas does without

            readable[name] = times.astype(pd.ArrowDtype(pa.array(times[:0]).type))
        except Exception:  # each kind of zone without a known name fails in a way of its own
            readable[name] = times.dt.tz_convert("UTC")
    held = native.copy(deep=False)
    for name, times in readable.items():
        held[name] = times
    return nw.from_native(held, eager_only=True)


def open_table(data: object, field: str = "data") -> nw.DataFrame:
    """The table behind narwhals, refused unless one of BACKENDS with a name for each column."""
    try:
        frame = behind(data)
    except nw.exceptions.DuplicateError:
        route = f"{field}=<the table with a different name for every column>"
        refuse("invalid_option", field=field, value=data, route=route)
    except TypeError:
        frame = None
    if frame is None or str(frame.implementation) not in BACKENDS:
        route = f"{field}=<a polars, pandas or pyarrow table in memory; .collect() a lazy one>"
        refuse("invalid_option", field=field, value=data, allowed=BACKENDS, route=route)
    return frame


def missing(column: nw.Series) -> np.ndarray:
    """Which cells of a column hold no value: null, or NaN, whichever its library keeps."""
    return absent(column).to_numpy()


def absent(column: nw.Series) -> nw.Series:
    """The same as a column of its library."""
    null = column.is_null()
    return null | column.is_nan() if column.dtype.is_float() else null


def holds(column: nw.Series) -> str | None:
    """What a column holds, as a word of `cells.Schema`; None for lists and the like."""
    kind = column.dtype
    if kind.is_numeric() or missing(column).all():
        return "number"
    if kind == nw.Boolean:
        return "boolean"
    if kind.is_temporal():
        return "time"
    if kind == nw.Object:
        cells = zip(column.to_list(), missing(column), strict=True)
        values = [value for value, gone in cells if not gone]
        if all(isinstance(x, Number) and not isinstance(x, bool) for x in values):
            return "number"
        return "category" if all(label(x) is not None for x in values) else None
    return "category" if kind in (nw.String, nw.Categorical, nw.Enum) else None


def read_numbers(column: nw.Series, role: str = "metrics", *, shown: bool = False) -> np.ndarray:
    """A metric's column as floats, NaN where missing; text that spells a number is one (§1.3).

    `shown` lets a refusal quote a value: not of a column that may hold ids.
    """
    kind, gone = column.dtype, missing(column)
    if kind.is_integer():  # past 2**53 pyarrow's own cast fails where the others round
        return column.to_numpy().astype(np.float64)
    if kind.is_numeric() or kind == nw.Boolean:
        return column.cast(nw.Float64).to_numpy()
    values = np.full(len(gone), math.nan)
    if kind in (nw.String, nw.Object):
        cells = zip(column.to_list(), gone, strict=True)
        values = np.array([math.nan if absent else _spelled(cell) for cell, absent in cells])
    if faults := int((np.isnan(values) & ~gone).sum()):
        route = f"data=<the table with {column.name!r} as numbers>"
        details = {"type": str(kind), "rows": faults}
        if kind in (nw.String, nw.Object):
            cell = column[int(np.flatnonzero(np.isnan(values) & ~gone)[0])]
            if shown and len(str(cell)) <= SHOWN:
                details["value"] = cell if isinstance(cell, str) else str(cell)
            if change := _mended(column.name, column.filter(~absent(column)).to_list()):
                details["mend"] = mending(change)
        refuse("not_numeric", field=role, value=column.name, route=route, details=details)
    return values


def mending(change: str) -> str:
    """The line that changes a column of a table of any library, for a user to paste."""
    line = f"data = nw.from_native(data).with_columns({change}).to_native()"
    return f"import narwhals as nw; {line}"


def _mended(name: str, cells: Iterable[object]) -> str | None:
    """The code that makes numbers of a column of yes and no, or of money; None for any other."""
    if not all(isinstance(cell, str) for cell in cells):
        return None
    flags = {cell: FLAGS.get(cell.strip().lower()) for cell in sorted(set(cells))}
    if None not in flags.values():
        # Not `== 'yes'`, which would count an empty cell as no.
        return f"nw.col({name!r}).replace_strict({[*flags]}, {[*flags.values()]})"
    if all(MONEY.fullmatch(cell.strip()) or not math.isnan(_spelled(cell)) for cell in cells):
        return f"nw.col({name!r}).str.replace_all(r'[$£€¥,\\s]', '').cast(nw.Float64)"
    return None


def spelling_route(name: str, known: Iterable[str]) -> str:
    """One more way for a route when a label may be a known one, spelled differently; else empty."""
    folded = {one.strip().casefold(): one for one in known}
    near = get_close_matches(name.strip().casefold(), folded, n=1, cutoff=0.8)
    return f" or fix the spelling, if it is {folded[near[0]]!r}" if near else ""


def _spelled(cell: object) -> float:
    """The finite number a cell reads as, else NaN."""
    try:
        found = float(str(cell).strip())
    except ValueError:
        return math.nan
    return found if math.isfinite(found) else math.nan


def read_labels(column: nw.Series) -> dict[str, object]:
    """Each label of a column of arms, as text and in order -> the value of the column that reads so."""
    found: dict[str, object] = {}
    values = column.filter(~absent(column)).unique().to_list()
    for value in values:
        text = label(value)
        if text is None or text in found or text in RESERVED:
            reason = "it is reserved" if text in RESERVED else "two values of the column read so"
            route = f"data=<the table with other labels in {column.name!r}>"
            text = text if len(values) <= SHOWN else hidden(text)
            refuse("ambiguous_labels", field="arm", value=text, route=route, reason=reason)
        found[text] = value
    return {text: found[text] for text in in_order(found)}


def places(column: nw.Series, values: Sequence) -> np.ndarray:
    """Where each cell of a column without nulls stands among its distinct values."""
    if not len(column):
        return np.empty(0, dtype=np.int64)
    return column.replace_strict(values, range(len(values)), return_dtype=nw.Int64).to_numpy()


def numbered(column: nw.Series) -> np.ndarray:
    """A number from 0 for each distinct value of a column without nulls."""
    return places(column, column.unique().to_list())


def among(labels: np.ndarray, known: Sequence[str | None]) -> np.ndarray:
    """Labels as their places among the known ones; one after the last for any other."""
    held = labels.tolist()
    place = dict.fromkeys(held, len(known)) | {label: at for at, label in enumerate(known)}
    return np.fromiter(map(place.__getitem__, held), np.int64, len(held))


def as_labels(column: nw.Series) -> np.ndarray:
    """A category's labels as text, None where missing."""
    cells = as_values(column)
    read_as = {value: label(value) for value in set(cells)}  # a label each, not one per unit
    return np.array([read_as[cell] for cell in cells], dtype=object)


def as_values(column: nw.Series) -> list:
    """A column as Python values, None where missing."""
    return [None if gone else x for x, gone in zip(column.to_list(), missing(column), strict=True)]
