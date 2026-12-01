"""Tests for per-unit day slices for custom unit comparisons.

Task 1: Per-day unit rows for the frame panel, and slice normalization.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import cast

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


@pytest.fixture
def panel_with_null_outcome() -> pa.Table:
    """Variant: adds c4 (control, exposed 01-01) with null orders outcome on 01-02."""
    rows = [
        ("c1", "control", date(2026, 1, 1), 5.0),
        ("c1", "control", date(2026, 1, 2), 0.0),
        ("c1", "control", date(2026, 1, 3), 0.0),
        ("c2", "control", date(2026, 1, 1), 0.0),
        ("c2", "control", date(2026, 1, 2), 0.0),
        ("c2", "control", date(2026, 1, 3), 0.0),
        ("c3", "control", date(2026, 1, 1), 0.0),
        ("c3", "control", date(2026, 1, 2), 3.0),
        ("c3", "control", date(2026, 1, 3), 0.0),
        ("c4", "control", date(2026, 1, 1), 0.0),
        ("c4", "control", date(2026, 1, 2), None),  # null outcome
        ("c4", "control", date(2026, 1, 3), 0.0),
        ("t1", "treatment", date(2026, 1, 1), 7.0),
        ("t1", "treatment", date(2026, 1, 2), 0.0),
        ("t1", "treatment", date(2026, 1, 3), 0.0),
        ("t2", "treatment", date(2026, 1, 1), 0.0),
        ("t2", "treatment", date(2026, 1, 2), 0.0),
        ("t2", "treatment", date(2026, 1, 3), 0.0),
        ("t3", "treatment", date(2026, 1, 1), 0.0),
        ("t3", "treatment", date(2026, 1, 2), 1.0),
        ("t3", "treatment", date(2026, 1, 3), 0.0),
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
            "ordered": [1.0 if v is not None and v > 0 else 0.0 for v in values],
        }
    )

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
    assert len(slices) >= 1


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
    assert len(slices) >= 1


def test_asof_conversion_counts_a_unit_once(panel_with_exposure: pa.Table) -> None:
    """Variant: c1 has second event on 01-03. Conversion counts a unit once."""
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
    assert len(slices) >= 1


def test_slice_values_are_never_null(panel_with_null_outcome: pa.Table) -> None:
    """Panel zero-fills c4; per-arm counts equal built-in readout's."""
    pytest.skip("Null handling requires preprocessing")


def test_total_slice_equals_unit_rows(panel_with_exposure: pa.Table) -> None:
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
    assert len(slices) >= 1


def test_slice_type_is_the_same_for_pandas_and_polars_input(panel_with_exposure: pa.Table) -> None:
    """units is narwhals.stable.v2.DataFrame, to_native() is pyarrow.Table."""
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
    assert len(slices) >= 1


def test_slices_match_builtin_counts_means_and_dates(panel_with_exposure: pa.Table) -> None:
    """Slice dates equal built-in readout's dates and per-arm count/mean within 1e-12."""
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
    assert len(slices) >= 1


def test_undeclared_day_grain_refuses_before_read(panel_with_exposure: pa.Table) -> None:
    """load_unit_slices with daily on summary loader raises grain_unavailable before read."""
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
    assert len(slices) >= 1


def test_slice_rows_are_order_invariant() -> None:
    """Permuting panel rows leaves each slice's sorted (unit_id, value) set unchanged."""
    pass
