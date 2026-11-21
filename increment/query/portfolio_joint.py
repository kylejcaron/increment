"""Reduce two outcomes on one matched unit relation, never on marginal feeds."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from math import isfinite
from typing import TYPE_CHECKING

import ibis

from increment.errors import refuse
from increment.estimation.portfolio_joint import _PAIRING, _PairedArm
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


def read_joint_moments(
    relation: ir.Table,
    fetch: Callable[[ir.Table], pa.Table],
    *,
    unit: str,
    arm: str,
    outcomes: tuple[str, str],
    assigned_counts: Mapping[str, int],
) -> dict[str, _PairedArm]:
    """Check paired completeness and return only one small aggregate per assigned arm."""
    counts = dict(assigned_counts)
    if len(counts) not in (2, 3) or min(counts.values()) < 2:
        refuse(_PAIRING, reason="expected two or three registered arms with at least two units")
    if len({unit, arm, *outcomes}) != 4 or not {unit, arm, *outcomes} <= set(relation.columns):
        refuse(_PAIRING, reason="expected distinct unit, arm and two outcome columns")
    summary = _paired_summary(relation, unit=unit, arm=arm, outcomes=outcomes)
    groups = fetch(summary.limit(len(counts) + 1)).to_pylist()
    if {row["arm"]: row["n"] for row in groups} != counts or any(row["invalid"] for row in groups):
        refuse(_PAIRING, reason="missing, duplicate, unexpected or nonfinite unit evidence")
    result = {}
    for row in groups:
        n = row["n"]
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
) -> dict[str, _PairedArm]:
    """Reduce complete assigned outcomes without opening a second warehouse snapshot."""
    if source._session._source_tables is None:
        refuse(_PAIRING, reason="warehouse outcomes are not pinned to one source capture")
    first, second = request.metrics
    counts = source.unit_counts()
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
