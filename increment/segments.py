"""Rows by segment: which units a segment holds, and a caution about the small ones.

A segment is one value of one column. Its rows are the plain comparison of its own units, so no
estimator knows of segments, and their family is the plan's. Section numbers are those of
docs/development/methods/segments.md.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import NamedTuple

import narwhals as nw
import numpy as np

from increment.cells import Note, Row
from increment.compare import FEW_CLUSTERS
from increment.design import in_order, label
from increment.errors import listed, refuse
from increment.numerics import SKEWED_GAP, gap_skewness
from increment.spec import Spec

MISSING = "__null__"  # the segment of units without a value; text that reads so joins them (§1.2)
MANY = 100  # segments beyond which those without numbers are noted
FEW = 50  # units in an arm below which a segment is noted (§10)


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
    named = isinstance(columns, list | tuple) and all(isinstance(one, str) for one in columns)
    if not named or len({*columns}) < len(columns):
        route, reason = "by=['<column>']", "it is a list of columns, each once"
        refuse("invalid_option", field="by", value=by, route=route, reason=reason)
    for column in columns:
        spec.adding(by=column)  # refused as it would be in `analyze`
    return tuple(columns)


def small_groups(rows: Iterable[Row]) -> tuple[Note, ...]:
    """A note per metric on the segments, or the days, whose estimate rests on fewer than FEW units
    in an arm, or, where whole clusters were assigned, on fewer than FEW_CLUSTERS in both.
    """
    found: dict[tuple[str, str | None], dict[str, dict]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key, counts, clusters = row.key, (row.n_control, row.n_treatment), row.clusters
        code, group = "small_days", label(key.date)
        if key.date is None:
            code, group = "few_clusters" if clusters else "small_segments", key.segment
        if group is None or None in counts or not (row.lift or row.diff):
            continue
        if sum(clusters) < FEW_CLUSTERS if clusters else min(counts) < FEW:
            found[code, key.metric][group][key.arm] = list(clusters or counts)
    few = f"an arm has fewer than {FEW} units"
    thin = f"intervals can be too narrow, with fewer than {FEW_CLUSTERS} clusters in both arms,"
    # The details of a segment: arm -> how many control has and how many the arm has.
    said = {
        "small_segments": lambda held: (f"{few} in {listed(held, 'segments')}", {"units": held}),
        "few_clusters": lambda held: (f"{thin} in {listed(held, 'segments')}", {"clusters": held}),
        "small_days": lambda held: (f"{few} on {listed(held, 'days')}", {"days": [*held]}),
    }
    notes = [(code, metric, *said[code](dict(held))) for (code, metric), held in found.items()]
    return tuple(Note(code, text, metric, details=details) for code, metric, text, details in notes)


def many_segments(rows: Iterable[Row], by: str | None) -> tuple[Note, ...]:
    """A note on a column with more than MANY values, most of which are no segment to compare."""
    found: dict[str, bool] = {}
    for row in rows if by is not None else ():
        segment = row.key.segment
        found[segment] = found.get(segment, False) or bool(row.lift or row.diff)
    told, segments = sum(found.values()), len(found)
    if segments <= MANY or 2 * told >= segments:
        return ()
    text = f"by={by!r} makes {segments:,} segments, and {segments - told:,} of them have no numbers"
    return (Note("many_segments", text, details={"segments": segments, "with_numbers": told}),)


def skewed_segments(
    rows: Iterable[Row], skewness: Mapping[tuple[str, str], float], cautions: Iterable[Note]
) -> tuple[Note, ...]:
    """A note per metric whose rows by segment raise false alarms more often than their level says:
    its values are skewed and the arms unequal, or a ratio's denominator is skewed.

    Segments are selected at levels far below `alpha`, where the interval of a skewed mean is off
    the most.
    """
    found: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for note in cautions:
        if note.code == "skewed_denominator" and note.segment is not None and note.date is None:
            found[note.metric].setdefault(note.segment, {})
    for row in rows:
        beyond, counts = skewness.get(row.key[0:3:2]), (row.n_control, row.n_treatment)
        noted = beyond is not None and None not in counts
        if noted and gap_skewness(beyond, *counts) >= SKEWED_GAP:
            found[row.key.metric][row.key.segment] = {"skewness": beyond}
    return tuple(
        Note(
            "skewed_segments",
            f"its values are skewed, for arms of these sizes, in {listed(segments, 'segments')}: segments "
            "without any effect can be reported far more often than the level says",
            metric,
            details={"segments": dict(segments)},
        )
        for metric, segments in found.items()
    )
