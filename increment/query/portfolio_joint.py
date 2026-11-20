"""Reduce two outcomes on one matched unit relation, never on marginal feeds."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from math import isfinite
from typing import TYPE_CHECKING, cast

import ibis

from increment.errors import CapabilityError, RefusalSpec, refuse
from increment.estimation.portfolio_joint import _PairedArm
from increment.query._nonfinite import nonfinite_parts
from increment.semantics.design import Randomized
from increment.semantics.models import MeanMetric

if TYPE_CHECKING:
    import ibis.expr.types as ir
    import pyarrow as pa

    from increment.query.native_source import DefinitionsMomentSource

_PAIRING = RefusalSpec(
    "portfolio.joint.incomplete_pairing",
    CapabilityError,
    template="Joint effects require both outcomes on each assigned unit: {reason}.",
)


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


def _read_joint_moments(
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
        if not all(map(isfinite, scatter)) or min(scatter[0], scatter[2]) < 0:
            refuse(_PAIRING, reason="the centered arm scatter is outside numeric range")
        result[row["arm"]] = _PairedArm(n, (mx, my), (dx, dy), scatter)
    return result


def _capture_definition_joint(
    source: DefinitionsMomentSource, *, objectives: tuple[str, str]
) -> dict[str, _PairedArm]:
    """Reduce complete assigned outcomes from one pinned definitions execution."""
    design = source.context.design
    by_name = {metric.name: metric for metric in source.context.metrics}
    if (
        not isinstance(design, Randomized)
        or design.allocation_scheme != "independent"
        or not design.allocation
        or not 2 <= len(design.allocation) <= 3
        or source.context.cluster is not None
    ):
        refuse(_PAIRING, reason="expected a complete independent randomized arm declaration")
    if len(set(objectives)) != 2 or not set(objectives) <= by_name.keys():
        refuse(_PAIRING, reason="expected two distinct declared outcomes")
    first, second = (by_name[name] for name in objectives)
    if any(not isinstance(m, MeanMetric) or m.winsorization is not None for m in (first, second)):
        refuse(_PAIRING, reason="expected two untransformed mean outcomes")
    with source.readout_snapshot(metrics=(first, second), population="assigned") as captured:
        pinned = cast("DefinitionsMomentSource", captured)
        counts = pinned.unit_counts()
        if counts.keys() != design.allocation.keys():
            refuse(_PAIRING, reason="assigned arms do not match the declared allocation")
        with (
            pinned._unit_relation(first, outcome_stage="raw") as (left, fetch),
            pinned._unit_relation(second, outcome_stage="raw") as (right, _),
        ):
            # Keep missing and conflicting keys visible to the grouped validation.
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
            return _read_joint_moments(
                paired, fetch, unit="unit", arm="arm", outcomes=("x", "y"), assigned_counts=counts
            )
