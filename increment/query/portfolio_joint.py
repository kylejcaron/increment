"""Reduce outcomes on one matched unit relation, never on marginal feeds."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from functools import reduce
from math import isfinite
from operator import or_
from typing import TYPE_CHECKING

import ibis

from increment.errors import refuse
from increment.estimation.portfolio_joint import _PAIRING, _PairedArm
from increment.estimation.portfolio_joint_nd import _PairedArmND, _upper_triangle
from increment.query._nonfinite import nonfinite_parts

if TYPE_CHECKING:
    import ibis.expr.types as ir
    import pyarrow as pa

    from increment._evidence_types import JointMomentsRequest
    from increment.query.native_source import DefinitionsMomentSource


def _paired_summary(
    relation: ir.Table, *, unit: str, arm: str, outcomes: tuple[str, str]
) -> ir.Table:
    data = relation.select(
        uid=relation[unit],
        arm=relation[arm],
        x=relation[outcomes[0]].cast("float64"),
        y=relation[outcomes[1]].cast("float64"),
    )
    x_nan, x_inf = nonfinite_parts(data.x)
    y_nan, y_inf = nonfinite_parts(data.y)
    invalid = data.x.isnull() | data.y.isnull() | x_nan | x_inf | y_nan | y_inf
    by_arm = ibis.window(group_by=data.arm)
    centered = data.mutate(
        invalid=invalid,
        repeats=data.count().over(ibis.window(group_by=data.uid)),
        mx=(data.x.min().over(by_arm) == data.x.max().over(by_arm)).ifelse(
            data.x.min().over(by_arm), data.x.mean().over(by_arm)
        ),
        my=(data.y.min().over(by_arm) == data.y.max().over(by_arm)).ifelse(
            data.y.min().over(by_arm), data.y.mean().over(by_arm)
        ),
    )
    dx, dy = centered.x - centered.mx, centered.y - centered.my
    bad = centered.uid.isnull() | (centered.repeats != 1) | centered.invalid
    return centered.group_by("arm").aggregate(
        n=centered.count(),
        invalid=centered.count(where=bad),
        mx=centered.mx.max(),
        my=centered.my.max(),
        sx=dx.sum(),
        sy=dy.sum(),
        xx=(dx * dx).sum(),
        xy=(dx * dy).sum(),
        yy=(dy * dy).sum(),
    )


def _paired_summary_nd(
    relation: ir.Table,
    *,
    unit: str,
    arm: str,
    outcomes: tuple[str, ...],
    triangle: tuple[tuple[int, int], ...],
) -> ir.Table:
    names = tuple(f"v{i}" for i in range(len(outcomes)))
    data = relation.select(
        uid=relation[unit],
        arm=relation[arm],
        **{
            name: relation[outcome].cast("float64")
            for name, outcome in zip(names, outcomes, strict=True)
        },
    )
    by_arm = ibis.window(group_by=data.arm)
    invalid = []
    references = {}
    for i, name in enumerate(names):
        value = data[name]
        is_nan, is_inf = nonfinite_parts(value)
        invalid.append(value.isnull() | is_nan | is_inf)
        minimum = value.min().over(by_arm)
        references[f"m{i}"] = (minimum == value.max().over(by_arm)).ifelse(
            minimum, value.mean().over(by_arm)
        )
    centered = data.mutate(
        invalid=reduce(or_, invalid),
        repeats=data.count().over(ibis.window(group_by=data.uid)),
        **references,
    )
    deviations = tuple(centered[name] - centered[f"m{i}"] for i, name in enumerate(names))
    bad = centered.uid.isnull() | (centered.repeats != 1) | centered.invalid
    return centered.group_by("arm").aggregate(
        n=centered.count(),
        invalid=centered.count(where=bad),
        **{f"m{i}": centered[f"m{i}"].max() for i in range(len(names))},
        **{f"s{i}": value.sum() for i, value in enumerate(deviations)},
        **{f"q{k}": (deviations[i] * deviations[j]).sum() for k, (i, j) in enumerate(triangle)},
    )


def read_joint_moments(
    relation: ir.Table,
    fetch: Callable[[ir.Table], pa.Table],
    *,
    unit: str,
    arm: str,
    outcomes: tuple[str, ...],
    assigned_counts: Mapping[str, int],
) -> dict[str, _PairedArm | _PairedArmND]:
    """Check paired completeness and return only one small aggregate per assigned arm."""
    counts = dict(assigned_counts)
    if len(counts) not in (2, 3) or min(counts.values()) < 2:
        refuse(_PAIRING, reason="expected two or three registered arms with at least two units")
    width = len(outcomes)
    expected = {unit, arm, *outcomes}
    if width < 2 or len(expected) != width + 2 or not expected <= set(relation.columns):
        refuse(
            _PAIRING,
            reason=(
                "expected distinct unit, arm and two outcome columns"
                if width == 2
                else "expected distinct unit, arm and outcome columns"
            ),
        )
    triangle = tuple(_upper_triangle(width)) if width > 2 else ()
    if len(outcomes) == 2:
        summary = _paired_summary(relation, unit=unit, arm=arm, outcomes=outcomes)
    else:
        summary = _paired_summary_nd(
            relation, unit=unit, arm=arm, outcomes=outcomes, triangle=triangle
        )
    groups = fetch(summary.limit(len(counts) + 1)).to_pylist()
    if {row["arm"]: row["n"] for row in groups} != counts or any(row["invalid"] for row in groups):
        refuse(_PAIRING, reason="missing, duplicate, unexpected or nonfinite unit evidence")
    result: dict[str, _PairedArm | _PairedArmND] = {}
    for row in groups:
        n = row["n"]
        if width > 2:
            references = tuple(row[f"m{i}"] for i in range(width))
            sums = tuple(row[f"s{i}"] for i in range(width))
            products = tuple(row[f"q{k}"] for k in range(len(triangle)))
            if not all(
                value is not None and isfinite(value) for value in (*references, *sums, *products)
            ):
                refuse(_PAIRING, reason="the centered arm moments are outside numeric range")
            offsets = tuple(total / n for total in sums)
            centered = tuple(
                product - offsets[i] * sums[j]
                for (i, j), product in zip(triangle, products, strict=True)
            )
            result[row["arm"]] = _PairedArmND(n, references, offsets, centered)
            continue
        keys = ("mx", "my", "sx", "sy", "xx", "xy", "yy")
        mx, my, sx, sy, xx, xy, yy = (row[column] for column in keys)
        if not all(value is not None and isfinite(value) for value in (mx, my, sx, sy, xx, xy, yy)):
            refuse(_PAIRING, reason="the centered arm moments are outside numeric range")
        dx, dy = sx / n, sy / n
        # First residual moments need not sum to zero around the rounded reference.
        scatter = (xx - dx * sx, xy - dx * sy, yy - dy * sy)
        result[row["arm"]] = _PairedArm(n, (mx, my), (dx, dy), scatter)
    return result


def read_pinned_joint(
    source: DefinitionsMomentSource, request: JointMomentsRequest
) -> dict[str, _PairedArm | _PairedArmND]:
    """Reduce complete assigned outcomes without opening a second warehouse snapshot."""
    if source._session._source_tables is None:
        refuse(_PAIRING, reason="warehouse outcomes are not pinned to one source capture")
    if len(request.metrics) < 2:
        refuse(_PAIRING, reason="expected at least two measured outcomes")
    counts = source.unit_counts()
    if len(request.metrics) > 2:
        return _read_pinned_joint_nd(source, request, counts)
    first, second = request.metrics
    with (
        source._unit_relation(first, outcome_stage="raw") as (left, fetch),
        source._unit_relation(second, outcome_stage="raw") as (right, _),
    ):
        joined = left.outer_join(
            right,
            (left.unit_id == right.unit_id) & (left.group_id == right.group_id),
        )
        paired = joined.select(
            unit=ibis.coalesce(joined.unit_id, joined.unit_id_right),
            arm=ibis.coalesce(joined.group_id, joined.group_id_right),
            x=joined.y,
            y=joined.y_right,
        )
        return read_joint_moments(
            paired, fetch, unit="unit", arm="arm", outcomes=("x", "y"), assigned_counts=counts
        )


def _read_pinned_joint_nd(
    source: DefinitionsMomentSource, request: JointMomentsRequest, counts: Mapping[str, int]
) -> dict[str, _PairedArm | _PairedArmND]:
    aliases = tuple(f"outcome{i}" for i in range(len(request.metrics)))
    with ExitStack() as stack:
        first, fetch = stack.enter_context(
            source._unit_relation(request.metrics[0], outcome_stage="raw")
        )
        paired = first.select(unit=first.unit_id, arm=first.group_id, **{aliases[0]: first.y})
        for i, metric in enumerate(request.metrics[1:], start=1):
            relation, _ = stack.enter_context(source._unit_relation(metric, outcome_stage="raw"))
            right = relation.select(
                uid=relation.unit_id, group_label=relation.group_id, **{aliases[i]: relation.y}
            )
            if i > 1:
                # Give the previous join's coalesced keys their own relation scope.
                paired = paired.view()
            joined = paired.outer_join(
                right, (paired.unit == right.uid) & (paired.arm == right.group_label)
            )
            paired = joined.select(
                *(joined[alias] for alias in aliases[: i + 1]),
                unit=ibis.coalesce(joined.unit, joined.uid),
                arm=ibis.coalesce(joined.arm, joined.group_label),
            )
        return read_joint_moments(
            paired, fetch, unit="unit", arm="arm", outcomes=aliases, assigned_counts=counts
        )
