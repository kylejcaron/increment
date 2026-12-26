"""Rows by segment: which units a segment holds, and a caution about the small ones.

A segment is one value of one column. Its rows are the plain comparison of its own units, so no
estimator knows of segments, and their family is the plan's. Section numbers are those of
pilot/features/segments/method.md.
"""

from collections import defaultdict
from collections.abc import Collection, Iterable
from typing import NamedTuple

import narwhals as nw
import numpy as np

from incr.cells import Note, Row
from incr.design import in_order, label
from incr.errors import refuse
from incr.spec import Spec

MISSING = "__null__"  # the segment of units without a value; text that reads so joins them (§1.2)
FEW = 50  # units in an arm below which a segment is noted (§10)
SHOWN = 20  # labels a message lists: a column of more may be the wrong one, such as an address


class Split(NamedTuple):
    """The units of a table by the value of one column."""

    labels: tuple[str, ...]  # of the segments seen, in the order of the rows
    place: np.ndarray  # of each unit, as the place of its segment in `labels`


def split(column: nw.Series, absent: nw.Series) -> Split:
    """The segment of every unit; `absent` says which have no value, a segment like any other."""
    present = column.filter(~absent)
    values = present.unique().to_list()
    read_as = [label(value) for value in values]
    if None in read_as:
        value, route = str(column.dtype), "by='<a column of text, numbers or dates>'"
        refuse("invalid_option", field="by", value=value, route=route)
    seen = {*read_as, *([MISSING] if len(present) < len(column) else [])}
    labels = tuple(in_order(seen))
    number = {text: place for place, text in enumerate(labels)}
    place = np.full(len(column), number.get(MISSING, 0), dtype=np.int64)
    if values:
        numbers = [number[text] for text in read_as]
        known = present.replace_strict(values, numbers, return_dtype=nw.Int64)
        place[~absent.to_numpy()] = known.to_numpy()
    return Split(labels, place)


def split_by(by: object, spec: Spec) -> tuple[str, ...]:
    """The columns a summary is split by: the spec's own, or those of `by`, each fit for the spec."""
    if by is None:
        return () if spec.by is None else (spec.by,)
    columns = (by,) if isinstance(by, str) else by
    listed = isinstance(columns, list | tuple) and all(isinstance(one, str) for one in columns)
    if not listed or len({*columns}) < len(columns):
        route, reason = "by=['<column>']", "it is a list of columns, each once"
        refuse("invalid_option", field="by", value=by, route=route, reason=reason)
    for column in columns:
        spec.adding(by=column)  # refused as it would be in `analyze`
    return tuple(columns)


def small_segments(rows: Iterable[Row]) -> tuple[Note, ...]:
    """A note per metric on the segments whose estimate rests on fewer than FEW units in an arm."""
    found: dict[str | None, dict[str, dict]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        counts = [row.n_control, row.n_treatment]
        estimated = (row.lift or row.diff) and None not in counts
        if row.key.segment is not None and estimated and min(counts) < FEW:
            found[row.key.metric][row.key.segment][row.key.arm] = counts
    return tuple(
        Note(
            "small_segments",
            f"an arm has fewer than {FEW} units in {_listed(segments)}",
            metric,
            details={"units": dict(segments)},  # segment -> arm -> control's units and the arm's
        )
        for metric, segments in found.items()
    )


def _listed(segments: Collection[str]) -> str:
    many = len(segments) > SHOWN
    return f"{len(segments)} segments" if many else f"these segments: {', '.join(segments)}"
