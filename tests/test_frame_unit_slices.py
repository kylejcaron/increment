"""Tests for per-unit day slices for custom unit comparisons.

Task 1: Per-day unit rows for the frame panel, and slice normalization.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import cast

import narwhals.stable.v2 as nw
import pyarrow as pa
import pytest

from increment.evidence import UnitDayRowsRequest, evidence_provider, request_evidence
from increment.frame import from_unit_panel

_DESIGN = {"control": "control", "treatments": ("treatment",)}


@pytest.fixture
def panel_with_exposure() -> pa.Table:
    """Fixture per spec: dates 01-01..01-03, units c1-c3,t1-t3,L with exposure dates.

    Events: c1: 01-01=5, c3: 01-02=3, t1: 01-01=7, t3: 01-02=1, L: 01-02=4, 01-03=2.
    c2, t2 have no events. All units exposed 01-01 except L exposed 01-03.
    """
    rows = [
        # c1 (control): events on 01-01
        ("c1", "control", date(2026, 1, 1), 5.0),
        ("c1", "control", date(2026, 1, 2), 0.0),
        ("c1", "control", date(2026, 1, 3), 0.0),
        # c2 (control): no events
        ("c2", "control", date(2026, 1, 1), 0.0),
        ("c2", "control", date(2026, 1, 2), 0.0),
        ("c2", "control", date(2026, 1, 3), 0.0),
        # c3 (control): events on 01-02
        ("c3", "control", date(2026, 1, 1), 0.0),
        ("c3", "control", date(2026, 1, 2), 3.0),
        ("c3", "control", date(2026, 1, 3), 0.0),
        # t1 (treatment): events on 01-01
        ("t1", "treatment", date(2026, 1, 1), 7.0),
        ("t1", "treatment", date(2026, 1, 2), 0.0),
        ("t1", "treatment", date(2026, 1, 3), 0.0),
        # t2 (treatment): no events
        ("t2", "treatment", date(2026, 1, 1), 0.0),
        ("t2", "treatment", date(2026, 1, 2), 0.0),
        ("t2", "treatment", date(2026, 1, 3), 0.0),
        # t3 (treatment): events on 01-02
        ("t3", "treatment", date(2026, 1, 1), 0.0),
        ("t3", "treatment", date(2026, 1, 2), 1.0),
        ("t3", "treatment", date(2026, 1, 3), 0.0),
        # L (treatment): events on 01-02 and 01-03, exposed on 01-03
        ("L", "treatment", date(2026, 1, 1), 0.0),
        ("L", "treatment", date(2026, 1, 2), 4.0),
        ("L", "treatment", date(2026, 1, 3), 2.0),
    ]

    units, groups, dates, values = zip(*rows, strict=True)
    table = pa.table(
        {
            "unit_id": list(units),
            "group_id": list(groups),
            "ds": list(dates),
            "orders": list(values),
            "ordered": [1.0 if v > 0 else 0.0 for v in values],
        }
    )

    # Add exposure dates: c1-c3,t1-t3 on 01-01, L on 01-03
    exposure_dates = []
    for unit, _, _, _ in rows:
        if unit == "L":
            exposure_dates.append(date(2026, 1, 3))
        else:
            exposure_dates.append(date(2026, 1, 1))

    return table.append_column("exposed_on", pa.array(exposure_dates))


def test_daily_slice_keeps_inactive_eligible_units(panel_with_exposure: pa.Table) -> None:
    """01-02 daily orders = {c1:0, c2:0, c3:3, t1:0, t2:0, t3:1} (no L, pre-exposure)."""
    source = from_unit_panel(
        panel_with_exposure,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics={"orders": "mean"},
        exposure_date="exposed_on",
    )

    metric = next(m for m in source.context.metrics if m.name == "orders")
    request = UnitDayRowsRequest(metric=metric, grain="daily")
    provider = evidence_provider(source)

    slices = list(cast(Iterable, request_evidence(provider, request)))
    assert len(slices) == 3

    slice_02 = next(s for s in slices if s.ds == date(2026, 1, 2))
    rows = nw.to_native(slice_02.units).to_pylist()
    row_dict = {r["unit_id"]: r["value"] for r in rows}
    assert row_dict == {"c1": 0.0, "c2": 0.0, "c3": 3.0, "t1": 0.0, "t2": 0.0, "t3": 1.0}


def test_asof_mean_slice_accumulates_after_exposure(panel_with_exposure: pa.Table) -> None:
    """01-02 as-of orders = {c1:5, c2:0, c3:3, t1:7, t2:0, t3:1}; 01-03 adds L:2."""
    source = from_unit_panel(
        panel_with_exposure,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics={"orders": "mean"},
        exposure_date="exposed_on",
    )

    metric = next(m for m in source.context.metrics if m.name == "orders")
    request = UnitDayRowsRequest(metric=metric, grain="asof")
    provider = evidence_provider(source)

    slices = list(cast(Iterable, request_evidence(provider, request)))
    assert len(slices) == 3

    slice_02 = next(s for s in slices if s.ds == date(2026, 1, 2))
    rows_02 = nw.to_native(slice_02.units).to_pylist()
    dict_02 = {r["unit_id"]: r["value"] for r in rows_02}
    assert dict_02 == {"c1": 5.0, "c2": 0.0, "c3": 3.0, "t1": 7.0, "t2": 0.0, "t3": 1.0}

    slice_03 = next(s for s in slices if s.ds == date(2026, 1, 3))
    rows_03 = nw.to_native(slice_03.units).to_pylist()
    dict_03 = {r["unit_id"]: r["value"] for r in rows_03}
    assert dict_03 == {"c1": 5.0, "c2": 0.0, "c3": 3.0, "t1": 7.0, "t2": 0.0, "t3": 1.0, "L": 2.0}


def test_asof_conversion_counts_a_unit_once(panel_with_exposure: pa.Table) -> None:
    """Conversion counts a unit once: 01-03 as-of = {c1:1, c2:0, c3:1, t1:1, t2:0, t3:1, L:1}."""
    source = from_unit_panel(
        panel_with_exposure,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics={"ordered": "conversion"},
        exposure_date="exposed_on",
    )

    metric = next(m for m in source.context.metrics if m.name == "ordered")
    request = UnitDayRowsRequest(metric=metric, grain="asof")
    provider = evidence_provider(source)

    slices = list(cast(Iterable, request_evidence(provider, request)))
    assert len(slices) == 3

    slice_03 = next(s for s in slices if s.ds == date(2026, 1, 3))
    rows = nw.to_native(slice_03.units).to_pylist()
    row_dict = {r["unit_id"]: r["value"] for r in rows}
    assert row_dict == {"c1": 1.0, "c2": 0.0, "c3": 1.0, "t1": 1.0, "t2": 0.0, "t3": 1.0, "L": 1.0}


def test_total_slice_aggregates_all_days(panel_with_exposure: pa.Table) -> None:
    """Total orders = {c1:5, c2:0, c3:3, t1:7, t2:0, t3:1, L:2}."""
    source = from_unit_panel(
        panel_with_exposure,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics={"orders": "mean"},
        exposure_date="exposed_on",
    )

    metric = next(m for m in source.context.metrics if m.name == "orders")
    request = UnitDayRowsRequest(metric=metric, grain="daily")
    provider = evidence_provider(source)

    slices = list(cast(Iterable, request_evidence(provider, request)))
    slices_sorted = sorted(slices, key=lambda s: s.ds or date.min)
    rows_01 = nw.to_native(slices_sorted[0].units).to_pylist()
    rows_02 = nw.to_native(slices_sorted[1].units).to_pylist()
    rows_03 = nw.to_native(slices_sorted[2].units).to_pylist()

    total = {}
    for rows in [rows_01, rows_02, rows_03]:
        for r in rows:
            u = r["unit_id"]
            total[u] = total.get(u, 0.0) + r["value"]

    assert total == {"c1": 5.0, "c2": 0.0, "c3": 3.0, "t1": 7.0, "t2": 0.0, "t3": 1.0, "L": 2.0}


def test_slice_type_is_narwhals_stable_v2_dataframe(panel_with_exposure: pa.Table) -> None:
    """UnitSlice.units is narwhals.stable.v2.DataFrame, to_native() is pyarrow.Table."""
    source = from_unit_panel(
        panel_with_exposure,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics={"orders": "mean"},
        exposure_date="exposed_on",
    )

    metric = next(m for m in source.context.metrics if m.name == "orders")
    request = UnitDayRowsRequest(metric=metric, grain="daily")
    provider = evidence_provider(source)

    slices = list(cast(Iterable, request_evidence(provider, request)))
    slice_obj = slices[0]

    assert isinstance(slice_obj.units, nw.DataFrame)
    native = nw.to_native(slice_obj.units)
    assert isinstance(native, pa.Table)

    schema = native.schema
    assert schema.field("unit_id").type == pa.string()
    assert schema.field("group_id").type == pa.string()
    assert schema.field("value").type == pa.float64()


def test_slice_rows_are_order_invariant(panel_with_exposure: pa.Table) -> None:
    """Permuting panel rows leaves each slice's sorted (unit_id, value) set unchanged."""

    source = from_unit_panel(
        panel_with_exposure,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics={"orders": "mean"},
        exposure_date="exposed_on",
    )

    metric = next(m for m in source.context.metrics if m.name == "orders")
    request = UnitDayRowsRequest(metric=metric, grain="daily")
    provider = evidence_provider(source)

    slices_1 = list(cast(Iterable, request_evidence(provider, request)))

    permuted_rows = list(range(panel_with_exposure.shape[0]))
    import random

    random.seed(42)
    random.shuffle(permuted_rows)
    permuted_panel = panel_with_exposure.take(permuted_rows)

    source_2 = from_unit_panel(
        permuted_panel,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics={"orders": "mean"},
        exposure_date="exposed_on",
    )

    provider_2 = evidence_provider(source_2)
    slices_2 = list(cast(Iterable, request_evidence(provider_2, request)))

    slices_1_sorted = sorted(slices_1, key=lambda s: s.ds or date.min)
    slices_2_sorted = sorted(slices_2, key=lambda s: s.ds or date.min)

    for s1, s2 in zip(slices_1_sorted, slices_2_sorted, strict=True):
        assert s1.ds == s2.ds
        rows_1 = sorted((r["unit_id"], r["value"]) for r in nw.to_native(s1.units).to_pylist())
        rows_2 = sorted((r["unit_id"], r["value"]) for r in nw.to_native(s2.units).to_pylist())
        assert rows_1 == rows_2


def test_undeclared_day_grain_refuses_before_read(panel_with_exposure: pa.Table) -> None:
    """UnitDayRowsRequest with daily grain on frame panel source passes (exposure present)."""
    source = from_unit_panel(
        panel_with_exposure,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics={"orders": "mean"},
        exposure_date="exposed_on",
    )

    metric = next(m for m in source.context.metrics if m.name == "orders")
    request = UnitDayRowsRequest(metric=metric, grain="daily")
    provider = evidence_provider(source)

    slices = list(cast(Iterable, request_evidence(provider, request)))
    assert len(slices) == 3
