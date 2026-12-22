"""Tests for per-unit day slices for custom unit comparisons.

Task 1: Per-day unit rows for the frame panel, and slice normalization.
"""

from __future__ import annotations

from datetime import date
from typing import Any, cast

import narwhals.stable.v2 as nw
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from increment import MetricSpec, View, from_frame, run
from increment._evidence_loaders import load_unit_rows, load_unit_slices
from increment._evidence_types import UnitDayRowsRequest
from increment.evidence import UnitRowsRequest, evidence_provider, request_evidence
from increment.frame import from_unit_panel
from tests.analysis_factory import held_source

_DESIGN = {"control": "control", "treatments": ("treatment",)}


def test_builtin_day_provider_keeps_the_loader_tuple_contract(
    panel_with_exposure: pa.Table,
) -> None:
    source = from_unit_panel(
        panel_with_exposure,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics={"orders": "mean"},
        exposure_date="exposed_on",
    )
    metric = next(metric for metric in source.context.metrics if metric.name == "orders")
    rows = request_evidence(
        evidence_provider(source), UnitDayRowsRequest(metric=metric, grain="daily")
    )
    ds, frame = next(cast(Any, rows))
    assert ds == date(2026, 1, 1)
    assert set(nw.from_native(frame, eager_only=True).columns) == {"ds", "unit_id", "group_id", "y"}


def _panel_with_exposure_table() -> pa.Table:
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
def panel_with_exposure() -> pa.Table:
    return _panel_with_exposure_table()


@pytest.mark.parametrize("budget", [10**9, 0])
def test_daily_slice_keeps_inactive_eligible_units(
    panel_with_exposure: pa.Table, monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    """01-02 daily orders = {c1:0, c2:0, c3:3, t1:0, t2:0, t3:1} (no L, pre-exposure)."""
    import increment.frame as frame_module

    monkeypatch.setattr(frame_module, "_DAY_PANEL_SCRATCH_BUDGET_BYTES", budget)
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
    slices = list(load_unit_slices(source, metric, "daily"))
    assert len(slices) == 3

    slice_02 = next(s for s in slices if s.ds == date(2026, 1, 2))
    rows = nw.to_native(slice_02.units).to_pylist()
    row_dict = {r["unit_id"]: r["value"] for r in rows}
    assert row_dict == {"c1": 0.0, "c2": 0.0, "c3": 3.0, "t1": 0.0, "t2": 0.0, "t3": 1.0}


@pytest.mark.parametrize("budget", [10**9, 0])
def test_asof_mean_slice_accumulates_after_exposure(
    panel_with_exposure: pa.Table, monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    """01-02 as-of orders = {c1:5, c2:0, c3:3, t1:7, t2:0, t3:1}; 01-03 adds L:2."""
    import increment.frame as frame_module

    monkeypatch.setattr(frame_module, "_DAY_PANEL_SCRATCH_BUDGET_BYTES", budget)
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
    slices = list(load_unit_slices(source, metric, "asof"))
    assert len(slices) == 3

    slice_02 = next(s for s in slices if s.ds == date(2026, 1, 2))
    rows_02 = nw.to_native(slice_02.units).to_pylist()
    dict_02 = {r["unit_id"]: r["value"] for r in rows_02}
    assert dict_02 == {"c1": 5.0, "c2": 0.0, "c3": 3.0, "t1": 7.0, "t2": 0.0, "t3": 1.0}

    slice_03 = next(s for s in slices if s.ds == date(2026, 1, 3))
    rows_03 = nw.to_native(slice_03.units).to_pylist()
    dict_03 = {r["unit_id"]: r["value"] for r in rows_03}
    assert dict_03 == {"c1": 5.0, "c2": 0.0, "c3": 3.0, "t1": 7.0, "t2": 0.0, "t3": 1.0, "L": 2.0}


@pytest.mark.parametrize("budget", [10**9, 0])
def test_asof_conversion_counts_a_unit_once(
    panel_with_exposure: pa.Table, monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    """Conversion counts a unit once: 01-03 as-of = {c1:1, c2:0, c3:1, t1:1, t2:0, t3:1, L:1}."""
    import increment.frame as frame_module

    monkeypatch.setattr(frame_module, "_DAY_PANEL_SCRATCH_BUDGET_BYTES", budget)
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
    slices = list(load_unit_slices(source, metric, "asof"))
    assert len(slices) == 3

    slice_03 = next(s for s in slices if s.ds == date(2026, 1, 3))
    rows = nw.to_native(slice_03.units).to_pylist()
    row_dict = {r["unit_id"]: r["value"] for r in rows}
    assert row_dict == {"c1": 1.0, "c2": 0.0, "c3": 1.0, "t1": 1.0, "t2": 0.0, "t3": 1.0, "L": 1.0}


def test_asof_skips_days_without_eligible_units(
    panel_with_exposure: pa.Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dense and streaming slices omit dates before every unit is exposed."""
    panel = panel_with_exposure.set_column(
        panel_with_exposure.schema.get_field_index("exposed_on"),
        "exposed_on",
        pa.array([date(2026, 1, 4)] * panel_with_exposure.num_rows),
    )
    source = from_unit_panel(
        panel,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics={"orders": "mean"},
        exposure_date="exposed_on",
    )
    metric = next(item for item in source.context.metrics if item.name == "orders")
    sequences = []
    for budget in (10**9, 0):
        monkeypatch.setattr("increment.frame._DAY_PANEL_SCRATCH_BUDGET_BYTES", budget)
        sequences.append([item.ds for item in load_unit_slices(source, metric, "asof")])
    assert sequences[0] == sequences[1]
    assert sequences[0] == []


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
    total_slice = next(load_unit_slices(source, metric, "total"))
    unit_rows = load_unit_rows(source, UnitRowsRequest(metric))
    expected_rows = cast(Any, nw.to_native(nw.from_native(unit_rows, eager_only=True))).to_pylist()
    expected = {row["unit_id"]: row["y"] for row in expected_rows}
    actual = {row["unit_id"]: row["value"] for row in nw.to_native(total_slice.units).to_pylist()}
    assert (
        actual
        == expected
        == {"c1": 5.0, "c2": 0.0, "c3": 3.0, "t1": 7.0, "t2": 0.0, "t3": 1.0, "L": 2.0}
    )


def test_slice_values_are_never_null(panel_with_exposure: pa.Table) -> None:
    """A null panel outcome is zero-filled before it reaches a per-unit slice."""
    c4 = pa.table(
        {
            "unit_id": ["c4"] * 3,
            "group_id": ["control"] * 3,
            "ds": [date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 3)],
            "orders": [0.0, None, 0.0],
            "ordered": [0.0, 0.0, 0.0],
            "exposed_on": [date(2026, 1, 1)] * 3,
        }
    )
    panel = pa.concat_tables([panel_with_exposure, c4])
    source = from_unit_panel(
        panel,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics=[MetricSpec(name="orders", missing="zero")],
        exposure_date="exposed_on",
    )
    metric = next(item for item in source.context.metrics if item.name == "orders")
    slices = list(load_unit_slices(source, metric, "daily"))
    assert all(
        row["value"] is not None for item in slices for row in nw.to_native(item.units).to_pylist()
    )
    experiment, reader = from_frame(
        panel,
        shape="panel",
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics=[MetricSpec(name="orders", missing="zero")],
        exposure_date="exposed_on",
    )
    with reader:
        readout = run(experiment, reader).readout(View.overall())
    total = next(load_unit_slices(source, metric, "total"))
    estimate = cast(Any, next(row for row in readout if row.metric == "orders"))
    rows = nw.to_native(total.units).to_pylist()
    assert estimate.n_control == sum(row["group_id"] == "control" for row in rows)
    assert estimate.n_treat == sum(row["group_id"] == "treatment" for row in rows)

    summary = pa.table(
        {
            "unit_id": ["c1", "c2", "c4", "t1", "t2"],
            "group_id": ["control"] * 3 + ["treatment"] * 2,
            "orders": [1.0, 2.0, None, 3.0, 4.0],
        }
    )
    summary_experiment, summary_reader = from_frame(
        summary,
        shape="summary",
        unit="unit_id",
        group="group_id",
        control="control",
        metrics=[MetricSpec(name="orders", missing="skip")],
    )
    with summary_reader:
        summary_source = cast(Any, held_source(summary_reader))
        summary_readout = run(summary_experiment, summary_reader).readout(View.overall())
        summary_metric = next(m for m in summary_source.context.metrics if m.name == "orders")
        whole_window = next(load_unit_slices(summary_source, summary_metric, "total"))
    summary_rows = nw.to_native(whole_window.units).to_pylist()
    assert "c4" not in {row["unit_id"] for row in summary_rows}
    estimate = cast(Any, next(row for row in summary_readout if row.metric == "orders"))
    assert estimate.n_control == sum(row["group_id"] == "control" for row in summary_rows)
    assert estimate.n_treat == sum(row["group_id"] == "treatment" for row in summary_rows)


def test_slices_match_builtin_counts_means_and_dates(panel_with_exposure: pa.Table) -> None:
    """Slices retain the same unit counts, means, and dates as public run readouts."""
    specs = [
        MetricSpec(name="orders", missing="zero"),
        MetricSpec(name="ordered", type="conversion", missing="zero"),
    ]
    experiment, reader = from_frame(
        panel_with_exposure,
        shape="panel",
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics=specs,
        exposure_date="exposed_on",
    )
    views = (
        View.overall(),
        View.daily(),
        View.asof(),
        View(view="asof", completion_policy=True),
    )
    experiment = experiment.with_views(*views[1:])
    with reader:
        source = cast(Any, held_source(reader))
        result = run(experiment, reader)
        for metric in source.context.metrics:
            for view, grain in (
                (views[0], "total"),
                (views[1], "daily"),
                (views[2], "asof"),
                (views[3], "asof"),
            ):
                _assert_slice_readout_parity(source, result, metric, view, grain)


def _assert_slice_readout_parity(
    source: Any, result: Any, metric: Any, view: Any, grain: str
) -> None:
    slices = list(load_unit_slices(source, metric, grain))
    readout = [row for row in result.readout(view) if row.metric == metric.name]
    if grain == "total":
        pairs = [(None, slices[0], readout[0])]
    else:
        by_date = {row.ds: row for row in readout}
        pairs = [(item.ds, item, by_date[item.ds]) for item in slices]
        assert {item.ds for item in slices} == set(by_date)
    for ds, item, estimate in pairs:
        _assert_one_slice_readout_parity(ds, item, estimate, grain)


def _assert_one_slice_readout_parity(ds: Any, item: Any, estimate: Any, grain: str) -> None:
    rows = nw.to_native(item.units).to_pylist()
    by_arm = {
        arm: [row["value"] for row in rows if row["group_id"] == arm]
        for arm in ("control", "treatment")
    }
    if grain != "total":
        assert estimate.ds == ds
    if estimate.n_control is None:
        assert estimate.unavailable == "nonpositive_mean"
        assert sum(by_arm["control"]) / len(by_arm["control"]) == 0.0
        return
    assert estimate.n_control == len(by_arm["control"])
    assert estimate.n_treat == len(by_arm["treatment"])
    assert estimate.mean_control == pytest.approx(
        sum(by_arm["control"]) / len(by_arm["control"]), abs=1e-12
    )
    assert estimate.mean_treat == pytest.approx(
        sum(by_arm["treatment"]) / len(by_arm["treatment"]), abs=1e-12
    )


def test_slice_type_is_the_same_for_pandas_and_polars_input() -> None:
    """Both dataframe backends normalize integer identities to a stable Arrow schema."""
    import polars as pl

    table = pa.table(
        {
            "uid": [1, 1, 2, 2],
            "arm": [0, 0, 1, 1],
            "day": [date(2026, 1, 1), date(2026, 1, 2)] * 2,
            "outcome": [2.0, 3.0, 4.0, 5.0],
            "exposure": [date(2026, 1, 1)] * 4,
        }
    )
    outputs = []
    for native in (table.to_pandas(), pl.from_arrow(table)):
        source = from_unit_panel(
            cast(Any, native),
            unit="uid",
            group="arm",
            date="day",
            control="0",
            metrics={"outcome": "mean"},
            exposure_date="exposure",
        )
        metric = next(item for item in source.context.metrics if item.name == "outcome")
        item = next(load_unit_slices(source, metric, "daily"))
        assert isinstance(item.units, nw.DataFrame)
        result = nw.to_native(item.units)
        assert isinstance(result, pa.Table)
        assert result.schema.field("unit_id").type == pa.string()
        assert result.schema.field("group_id").type == pa.string()
        assert result.schema.field("value").type == pa.float64()
        outputs.append(result.to_pylist())
    assert sorted(outputs[0], key=lambda row: row["unit_id"]) == sorted(
        outputs[1], key=lambda row: row["unit_id"]
    )


@given(order=st.permutations(tuple(range(21))))
@settings(deadline=None)
def test_slice_rows_are_order_invariant(order: tuple[int, ...]) -> None:
    """Permuting panel rows leaves each slice's sorted (unit_id, value) set unchanged."""
    panel_with_exposure = _panel_with_exposure_table()
    permuted_panel = panel_with_exposure.take(pa.array(order, type=pa.int64()))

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
    slices_1 = list(load_unit_slices(source, metric, "daily"))

    source_2 = from_unit_panel(
        permuted_panel,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics={"orders": "mean"},
        exposure_date="exposed_on",
    )

    slices_2 = list(load_unit_slices(source_2, metric, "daily"))

    slices_1_sorted = sorted(slices_1, key=lambda s: str(s.ds or date.min))
    slices_2_sorted = sorted(slices_2, key=lambda s: str(s.ds or date.min))

    for s1, s2 in zip(slices_1_sorted, slices_2_sorted, strict=True):
        assert s1.ds == s2.ds
        rows_1 = sorted((r["unit_id"], r["value"]) for r in nw.to_native(s1.units).to_pylist())
        rows_2 = sorted((r["unit_id"], r["value"]) for r in nw.to_native(s2.units).to_pylist())
        assert rows_1 == rows_2


def test_undeclared_day_grain_refuses_before_read(panel_with_exposure: pa.Table) -> None:
    """A panel without exposure refuses daily rows before acquiring them."""
    from increment.errors import CodedError

    source = from_unit_panel(
        panel_with_exposure,
        unit="unit_id",
        group="group_id",
        date="ds",
        control="control",
        metrics={"orders": "mean"},
    )

    metric = next(m for m in source.context.metrics if m.name == "orders")
    reads = []
    original = type(source).unit_day_rows

    def spy(self, request):
        reads.append(request)
        return original(self, request)

    import increment.frame as frame_module

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(frame_module.FramePanelSource, "unit_day_rows", spy)
        with pytest.raises(CodedError) as failure:
            list(load_unit_slices(source, metric, "daily"))
    assert failure.value.code == "evidence.grain_unavailable"
    assert reads == []
