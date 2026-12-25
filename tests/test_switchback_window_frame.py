"""Per-window coin-flip switchbacks on the frame route: admitted schedules and hand-derived estimates."""

from __future__ import annotations

import datetime
import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import polars as pl
import pytest
import scipy.stats

from increment import AnalysisPlan, MetricSpec, SwitchbackObservationSchedule, from_switchback_frame
from increment.declarations import Method
from increment.errors import CodedError, IncrementWarning
from increment.estimation.contrast_results import ContrastResult
from increment.estimation.multiplicity import row_multiplicity_status
from increment.estimation.results import contrast_p_value
from increment.evidence import BreakoutIdentity
from increment.kernel.contracts import View
from increment.power.core import _pilot_variance_bound
from increment.power.switchback_windows import SwitchbackWindowBaseline
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    SwitchbackAssignment,
    SwitchbackCalendar,
    SwitchbackWindow,
)
from increment.semantics.design import Randomized
from increment.semantics.models import InferenceSpec, MultiplicitySpec, Winsorization
from increment.semantics.unit_cycle import UnitCycleTApproximation
from increment.tables import contrast_results_to_readout
from increment.workflows import planning_baseline
from tests.analysis_factory import view_readout
from tests.parity_harness.matrix import WINDOW_LAW_SWITCHBACK_INTERACTIONS

# Frame fixtures are small, so the thin-arm and left-out-unit warnings fire here.
# Their codes and context are asserted in test_readouts_switchback.py.
pytestmark = [
    pytest.mark.filterwarnings(
        r"ignore:switchback.+ arm has \d+ windows:increment.errors.IncrementWarning"
    ),
    pytest.mark.filterwarnings(
        "ignore:switchback.+estimate covers:increment.errors.IncrementWarning"
    ),
]

# Arms per window (True = treated) and outcomes per window.
A = ((True, True, False, False), (10, 12, 7, 9))
B = ((True, True, True, False, False), (5, 9, 7, 4, 6))
A6 = ((True, True, False, False, False, False), (10, 12, 7, 9, 8, 8))
B6 = ((True, True, True, False, False, False), (5, 9, 7, 4, 6, 5))
S6 = (A6[0], (5, 9, 7, 4, 6, 5))
B_ONE = ((True,) * 5 + (False,), (10, 12, 7, 9, 8, 8))


@dataclass(frozen=True)
class _Outcome:
    row: Any = None
    code: str | None = None
    context: dict[str, Any] = field(default_factory=dict)


def _group(treated) -> str:
    """Group label of a window: a bool arm (True = treated) or an arm name."""
    if isinstance(treated, str):
        return treated
    return "treatment" if treated else "control"


def _window_rows(
    units, *, window: SwitchbackWindow, discarded_factor=1, sessions_zero=(), missing_windows=()
):
    """One row per logged step; washout and burn-out outcomes are scaled by ``discarded_factor``."""
    rows: list[dict[str, Any]] = []
    observed = range(window.washout_steps, window.washout_steps + window.observation_steps)
    for unit, (arms, orders) in units.items():
        for cycle, (treated, y) in enumerate(zip(arms, orders, strict=True)):
            if (unit, cycle) in missing_windows:
                continue
            for step in range(window.steps_per_period):
                outcome = float(y if step in observed else y * discarded_factor)
                rows.append(
                    {
                        "unit": unit,
                        "cycle": cycle,
                        "period": 0,
                        "step": step,
                        "group": _group(treated),
                        "orders": outcome,
                        "revenue": outcome,
                        "sessions": 0 if (unit, treated) in sessions_zero else 2,
                    }
                )
    return rows


def _covariate(unit, cycle):
    """Pre-period covariate of a unit's window, keyed by its original cycle.

    Distinct for every cycle of a unit, so each arm's windows within a unit vary.
    """
    return float(cycle + 2 * sum(map(ord, unit)))


def _forecast_rows(units):
    return [
        {
            "unit": unit,
            "cycle": cycle,
            "period": 0,
            "pre": _covariate(unit, cycle),
            "forecast_at": datetime.date(2026, 1, 1),
            "assigned_at": datetime.date(2026, 1, 2),
        }
        for unit, (arms, _) in units.items()
        for cycle in range(len(arms))
    ]


def _name_roles(rows, *, period, step, extra=None):
    """Rename the period and step keys to the frame's column names; None drops the column."""
    names = {"period": period, "step": step}
    named = []
    for row in rows:
        out = {}
        for key, value in row.items():
            name = names.get(key, key)
            if name is not None:
                out[name] = value
        out.update(extra or {})
        named.append(out)
    return named


def _schedule_log(units, *, period):
    # One assignment per unit and cycle; the period column exists only when the builder names it.
    rows = []
    for unit, (arms, _) in units.items():
        for cycle, treated in enumerate(arms):
            row = {"unit": unit, "cycle": cycle, "group": _group(treated)}
            if period is not None:
                row[period] = 0
            rows.append(row)
    return SwitchbackObservationSchedule(
        assignments=pl.DataFrame(rows),
        units=tuple(units),
        cycles=max(len(arms) for arms, _ in units.values()),
    )


def _frame_experiment(  # noqa: PLR0913
    units,
    *,
    independence_unit="unit_cycle",
    metrics=("orders",),
    window=None,
    discarded_factor=1,
    sessions_zero=(),
    allocation=None,
    contrast_reference=None,
    interaction=None,
    primary=None,
    probability=0.5,
    conversion=False,
    period="period",
    step="step",
    with_schedule=False,
    extra_columns=None,
    calendar=None,
    timestamp=None,
    forecast_rows=None,
    control_group="control",
    missing_windows=(),
    frame_transform=None,
):
    window = window or SwitchbackWindow(washout_steps=0, observation_steps=1)
    specs = []
    winsor = (
        {"winsorization": Winsorization(upper_value=10.0)} if interaction == "winsorization" else {}
    )
    for name in metrics:
        if name == "orders":
            specs.append(
                MetricSpec(name="orders", type="conversion" if conversion else "mean", **winsor)
            )
        elif name == "revenue":
            specs.append(MetricSpec(name="revenue", type="mean"))
        elif name == "orders_per_session":
            specs.append(
                MetricSpec(
                    name="orders_per_session",
                    type="ratio",
                    numerator="orders",
                    denominator="sessions",
                )
            )
        elif name == "orders_adj":
            specs.append(
                MetricSpec(
                    name="orders_adj",
                    value_column="orders",
                    type="mean",
                    decision_method=Method.cuped(covariates="pre"),
                )
            )
        else:
            raise AssertionError(name)
    assignment = SwitchbackAssignment(
        sequence=BernoulliWindowOrder(
            probability_treated=probability, independence_unit=independence_unit
        ),
        window=window,
        calendar=calendar,
    )
    references = {}
    if contrast_reference is not None:
        references = dict.fromkeys(metrics, contrast_reference)
    with_forecasts = interaction != "cuped_without_forecasts"
    if forecast_rows is None and "orders_adj" in metrics and with_forecasts:
        forecast_rows = _forecast_rows(units)
    forecasts = forecast_rows if "orders_adj" in metrics and with_forecasts else None
    rows = _name_roles(
        _window_rows(
            units,
            window=window,
            discarded_factor=discarded_factor,
            sessions_zero=sessions_zero,
            missing_windows=missing_windows,
        ),
        period=period,
        step=step,
        extra=extra_columns,
    )
    if calendar is not None and timestamp is not None:
        for row in rows:
            row[timestamp] = calendar.start + calendar.step * row["cycle"]
    frame = pl.DataFrame(rows)
    if frame_transform is not None:
        frame = frame_transform(frame)
    experiment, resolver = from_switchback_frame(
        frame,
        unit="unit",
        cycle="cycle",
        period=period,
        step=step,
        timestamp=timestamp,
        group="group",
        metrics=specs,
        identification=Randomized(control_group=control_group, allocation=allocation),
        assignment=assignment,
        experiment_id="exp",
        plan=AnalysisPlan(primary=primary or tuple(metrics), **_plan_options(interaction)),
        contrast_references=references or None,
        pre_assignment_forecasts=(
            pl.DataFrame(_name_roles(forecasts, period=period, step=None)) if forecasts else None
        ),
        schedule=_schedule_log(units, period=period) if with_schedule else None,
    )
    return experiment, resolver


# The store breakout view: the frame route's only breakout request.
_STORE_BREAKOUT_VIEW = View(view="breakout", segment=(BreakoutIdentity("store", None),))


def _frame_route(units, *, breakout=False, **options):
    experiment, resolver = _frame_experiment(units, **options)
    return view_readout(experiment, resolver, _STORE_BREAKOUT_VIEW if breakout else None)


def _plan_options(interaction):
    if interaction == "sequential":
        return {"inference": InferenceSpec(kind="always_valid")}
    if interaction == "multiplicity_policy":
        return {"view_multiplicity": MultiplicitySpec(correction="bh")}
    return {}


def _run_window_frame(units, **options) -> dict[str, Any]:
    return {row.metric: row for row in _frame_route(units, **options)}


def _run_window_frame_outcome(**options) -> _Outcome:
    try:
        return _Outcome(row=_frame_route(**options))
    except CodedError as error:
        return _Outcome(code=error.code, context=dict(error.context))


def _window_pilot_baseline(*, units, independence_unit, metric="orders"):
    """The planning baseline a per-window coin-flip pilot of *units* returns for *metric*."""
    experiment, reader = _frame_experiment(
        units, independence_unit=independence_unit, metrics=(metric,)
    )
    return planning_baseline(experiment, reader, metric)


def test_frame_route_reports_hand_derived_two_store_estimate():
    row = _run_window_frame({"a": A6, "b": B6}, independence_unit="unit_cycle")["orders"]
    assert row.estimate.value == pytest.approx(5 / 2)
    assert row.standard_error == pytest.approx(math.sqrt(17 / 24))
    assert row.dof == pytest.approx(867 / 211)


def test_single_store_unit_level_runs():
    row = _run_window_frame({"a": A}, independence_unit="unit_cycle")["orders"]
    assert row.dof == pytest.approx(2.0)  # one store is rectangular


def test_duplicating_the_shared_roster_leaves_estimate_and_error_unchanged():
    one = _run_window_frame({"a": A6}, independence_unit="shared_block")["orders"]
    two = _run_window_frame({"a": A6, "a2": A6}, independence_unit="shared_block")["orders"]
    assert (one.estimate.value, one.standard_error, one.dof) == pytest.approx(
        (3.0, math.sqrt(7 / 6), 147 / 109), rel=1e-12
    )
    assert (two.estimate.value, two.standard_error) == pytest.approx(
        (one.estimate.value, one.standard_error), rel=1e-12
    )


def test_shared_roster_reports_the_roster_mean_estimate():
    row = _run_window_frame({"a": A6, "b": S6}, independence_unit="shared_block")["orders"]
    assert (row.estimate.value, row.standard_error, row.dof) == pytest.approx(
        (9 / 4, math.sqrt(109 / 48), 35643 / 34993), rel=1e-12
    )


@pytest.mark.parametrize(
    ("windows", "probability", "controls", "refused"),
    [(6, 0.5, 2, False), (6, 0.5, 1, True), (14, 0.8, 2, False), (14, 0.8, 1, True)],
)
def test_one_unit_with_two_windows_per_arm_is_the_boundary(windows, probability, controls, refused):
    treated = windows - controls
    arms = (True,) * treated + (False,) * controls
    outcomes = tuple(range(1, windows + 1))
    outcome = _run_window_frame_outcome(
        units={"a": (arms, outcomes)}, independence_unit="unit_cycle", probability=probability
    )
    if refused:
        assert (outcome.code, outcome.context["reason"]) == (
            "source.frame.switchback.schedule",
            "insufficient_windows_per_arm",
        )
    else:
        assert outcome.row is not None


def test_unit_with_one_control_window_is_left_out_and_counted():
    kept = _run_window_frame({"a": A6}, independence_unit="unit_cycle")["orders"]
    row = _run_window_frame({"a": A6, "b": B_ONE}, independence_unit="unit_cycle")["orders"]
    assert (row.estimate.value, row.standard_error, row.dof) == pytest.approx(
        (kept.estimate.value, kept.standard_error, kept.dof), rel=1e-12
    )
    assert row.excluded_units == 1


def test_excluded_unit_counts_only_its_kept_windows_as_kept():
    row = _run_window_frame({"a": A6, "b": B_ONE}, independence_unit="unit_cycle")["orders"]
    assert (row.assigned_treated_windows, row.assigned_control_windows) == (7, 5)
    assert (row.treated_windows, row.control_windows) == (2, 4)


def test_no_unit_kept_refuses_with_the_schedule_reason():
    outcome = _run_window_frame_outcome(units={"a": B_ONE}, independence_unit="unit_cycle")
    assert (outcome.code, outcome.context["reason"]) == (
        "source.frame.switchback.schedule",
        "insufficient_windows_per_arm",
    )
    assert outcome.context["failing_unit_count"] == 1


def test_shared_series_with_one_control_window_refuses():
    outcome = _run_window_frame_outcome(
        units={"a": B_ONE, "b": B_ONE}, independence_unit="shared_block"
    )
    assert (outcome.code, outcome.context["reason"]) == (
        "source.frame.switchback.schedule",
        "insufficient_windows_per_arm",
    )
    assert outcome.context["failing_unit_count"] == 2


# Refusing requests the frame route can carry. Clustering has no argument on
# from_switchback_frame, so it is recorded by its construction cell and not exercised here.
# Breakouts are requested by reading the store breakout view.
_FRAME_WINDOW_LAW_REQUESTS = {
    "cuped_without_forecasts": {
        "metrics": ("orders_adj",),
        "interaction": "cuped_without_forecasts",
    },
    "sequential": {"interaction": "sequential"},
    "winsorization": {"interaction": "winsorization"},
    "multiplicity_policy": {"interaction": "multiplicity_policy"},
    "breakouts": {"breakout": True},
    "contrast_references": {"contrast_reference": UnitCycleTApproximation()},
}


def test_window_law_refusal_requests_match_the_record():
    refusing = {
        name
        for name, interaction in WINDOW_LAW_SWITCHBACK_INTERACTIONS.items()
        if interaction.frame is not None and interaction.frame.code is not None
    }
    assert set(_FRAME_WINDOW_LAW_REQUESTS) == refusing


@pytest.mark.parametrize("interaction", sorted(_FRAME_WINDOW_LAW_REQUESTS))
def test_window_law_interactions_refuse(interaction):
    record = WINDOW_LAW_SWITCHBACK_INTERACTIONS[interaction].frame
    assert record is not None
    outcome = _run_window_frame_outcome(
        units={"a": A6, "b": B6}, **_FRAME_WINDOW_LAW_REQUESTS[interaction]
    )
    assert outcome is not None
    assert outcome.code == record.code
    if interaction == "contrast_references":
        assert outcome.context["reason"] == "window_law_reference"


def test_shared_roster_disagreement_refuses():
    outcome = _run_window_frame_outcome(units={"a": A6, "b": B6}, independence_unit="shared_block")
    assert (outcome.code, outcome.context["reason"]) == (
        "source.frame.switchback.schedule",
        "shared_block_order_mismatch",
    )


def test_contrast_reference_refuses_for_window_law():
    outcome = _run_window_frame_outcome(
        units={"a": A6, "b": B6}, contrast_reference=UnitCycleTApproximation()
    )
    assert (outcome.code, outcome.context["reason"]) == (
        "source.switchback.contrast_reference",
        "window_law_reference",
    )


def test_window_law_reference_refuses_before_the_outcome_column_is_read(monkeypatch):
    _edit_window_rows(
        monkeypatch,
        lambda rows: [{k: v for k, v in row.items() if k != "orders"} for row in rows],
    )
    outcome = _run_window_frame_outcome(
        units={"a": A6, "b": B6}, contrast_reference=UnitCycleTApproximation()
    )
    assert (outcome.code, outcome.context["reason"]) == (
        "source.switchback.contrast_reference",
        "window_law_reference",
    )


def test_calendar_placement_never_precedes_the_window_law_refusal():
    # Every event time is null, so placing events would refuse on the calendar. The window-law
    # refusal needs no data read and must come first.
    calendar = SwitchbackCalendar(
        start=datetime.datetime(2026, 3, 2, tzinfo=datetime.UTC),
        step=datetime.timedelta(hours=1),
    )
    outcome = _run_window_frame_outcome(
        units={"a": A6, "b": B6},
        contrast_reference=UnitCycleTApproximation(),
        calendar=calendar,
        with_schedule=True,
        timestamp="at",
        step=None,
        extra_columns={"at": None},
    )
    assert (outcome.code, outcome.context["reason"]) == (
        "source.switchback.contrast_reference",
        "window_law_reference",
    )


def test_ratio_and_forecast_metrics_run_under_window_law():
    ratio = _run_window_frame({"a": A6, "b": B6}, metrics=("orders_per_session",))
    assert ratio["orders_per_session"].method == "switchback_window_welch_t"
    assert ratio["orders_per_session"].estimate.value == pytest.approx(5 / 4, rel=1e-12)
    # A6 has two treated windows, which is enough when B6 shares the forecast slope.
    forecast = _run_window_frame({"a": A6, "b": B6}, metrics=("orders_adj",))["orders_adj"]
    assert forecast.method == "switchback_window_welch_t"
    assert forecast.estimate is not None


@pytest.mark.parametrize("with_schedule", [False, True])
def test_washout_and_burnout_steps_are_discarded_in_every_window(with_schedule):
    # Discarded outcomes scale with the window's own outcome, so keeping any of them would move
    # the difference; adding one constant to both arms would cancel.
    rows = _run_window_frame(
        {"a": A6, "b": B6},
        window=SwitchbackWindow(washout_steps=1, observation_steps=1, burnout_steps=1),
        discarded_factor=1000,
        metrics=("orders", "orders_per_session"),
        with_schedule=with_schedule,
    )
    orders = rows["orders"]
    assert (orders.estimate.value, orders.standard_error, orders.dof) == pytest.approx(
        (5 / 2, math.sqrt(17 / 24), 867 / 211), rel=1e-12
    )
    assert rows["orders_per_session"].estimate.value == pytest.approx(5 / 4, rel=1e-12)


def test_two_primary_metrics_keep_their_own_decisions():
    rows = _run_window_frame({"a": A6, "b": B6}, metrics=("orders", "revenue"))
    for name in ("orders", "revenue"):
        assert rows[name].estimate is not None
        assert rows[name].alpha == pytest.approx(0.025)  # 0.05 split across the two primaries
        assert rows[name].role == "primary"
        assert row_multiplicity_status(rows[name]) == "declared_plan"


def test_zero_denominator_window_ratio_is_an_unavailable_row_in_run():
    rows = _run_window_frame(
        {"a": A}, metrics=("orders_per_session",), sessions_zero=(("a", False),)
    )
    row = rows["orders_per_session"]
    assert row.estimate is None
    assert row.failure_context["reason"] == "zero_denominator"


def test_window_table_reports_law_columns_and_the_decision_p_value():
    (table_row,) = _frame_route({"a": A6, "b": B6}).to_frame(backend="polars").to_dicts()
    assert table_row["treatment_probability"] == 0.5
    assert (table_row["treated_windows"], table_row["control_windows"]) == (5, 7)
    assert table_row["p_value"] == pytest.approx(
        2 * scipy.stats.t.sf((5 / 2) / math.sqrt(17 / 24), 867 / 211), rel=1e-12
    )
    decision = _run_window_frame({"a": A6, "b": B6})["orders"]
    assert table_row["p_value"] == contrast_p_value(decision)


def test_window_readout_row_reports_units_left_out_of_the_estimate():
    row = _run_window_frame({"a": A6, "b": B_ONE}, independence_unit="unit_cycle")["orders"]
    (readout_row,) = contrast_results_to_readout([row])
    assert readout_row["excluded_units"] == 1


def test_window_law_declares_one_period_per_cycle():
    assignment = SwitchbackAssignment(
        sequence=BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    assert assignment.periods_per_cycle == 1


def test_conversion_windows_take_any_event_not_event_count():
    # Two steps per window, both carrying the same 0/1 event flag. Window values are
    # any-event indicators, so treated mean 2/3 and control mean 1/3 give 1/3.
    # Summing the event counts per window would instead give 4/3 - 2/3 = 2/3.
    window = SwitchbackWindow(washout_steps=0, observation_steps=2)
    units = {"a": ((True, True, True, False, False, False), (1, 0, 1, 1, 0, 0))}
    converted = _run_window_frame(units, window=window, conversion=True)["orders"]
    assert converted.method == "switchback_window_welch_t"
    assert converted.estimate.value == pytest.approx(1 / 3, rel=1e-12)
    assert converted.aggregation == "any"


def test_conversion_and_ratio_on_the_same_column_keep_their_own_values():
    # Same fixture as the conversion test: window numerator totals are 2y, denominator totals
    # are 4 (two sessions per step). The conversion metric must stay the any-event indicator
    # (estimate 1/3); the ratio per window is y/2, so its estimate is (2/3 - 1/3) / 2 = 1/6.
    window = SwitchbackWindow(washout_steps=0, observation_steps=2)
    units = {"a": ((True, True, True, False, False, False), (1, 0, 1, 1, 0, 0))}
    results = _run_window_frame(
        units,
        window=window,
        metrics=("orders", "orders_per_session"),
        conversion=True,
    )
    assert results["orders"].estimate.value == pytest.approx(1 / 3, rel=1e-12)
    assert results["orders_per_session"].estimate.value == pytest.approx(1 / 6, rel=1e-12)


def test_window_law_without_a_treatment_group_refuses_with_expected_weights():
    outcome = _run_window_frame_outcome(
        units={"a": ((False,) * 6, (1,) * 6), "b": ((False,) * 6, (0,) * 6)}
    )
    assert (outcome.code, outcome.context["reason"]) == (
        "source.frame.switchback.identification",
        "invalid_allocation",
    )
    assert (
        outcome.context["expected_control_weight"],
        outcome.context["expected_treatment_weight"],
    ) == (
        0.5,
        0.5,
    )


def _edit_window_rows(monkeypatch, edit):
    original = _window_rows

    def edited(*args, **kwargs):
        return edit(original(*args, **kwargs))

    monkeypatch.setitem(globals(), "_window_rows", edited)


def test_missing_group_column_refuses_before_an_allocation_is_derived(monkeypatch):
    _edit_window_rows(
        monkeypatch,
        lambda rows: [{k: v for k, v in row.items() if k != "group"} for row in rows],
    )
    outcome = _run_window_frame_outcome(units={"a": A6, "b": B6})
    assert (outcome.code, outcome.context["reason"]) == (
        "source.frame.switchback.columns",
        "missing_column",
    )


def test_empty_group_label_refuses_with_the_label_reason_under_omitted_allocation(monkeypatch):
    def blank_treated(rows):
        for row in rows:
            if row["group"] == "treatment":
                row["group"] = ""
        return rows

    _edit_window_rows(monkeypatch, blank_treated)
    outcome = _run_window_frame_outcome(units={"a": A6, "b": B6})
    assert (outcome.code, outcome.context["reason"]) == (
        "source.frame.switchback.columns",
        "empty_label",
    )


def test_null_group_label_refuses_as_missingness_under_omitted_allocation(monkeypatch):
    def null_treated(rows):
        for row in rows:
            if row["group"] == "treatment":
                row["group"] = None
        return rows

    _edit_window_rows(monkeypatch, null_treated)
    outcome = _run_window_frame_outcome(units={"a": A6, "b": B6})
    assert (outcome.code, outcome.context["reason"]) == (
        "source.frame.switchback.missingness",
        "null_group",
    )


def test_nan_group_label_refuses_as_missingness_under_omitted_allocation(monkeypatch):
    def float_labels_with_nan(rows):
        for row in rows:
            row["group"] = 1.0 if row["group"] == "treatment" else 0.0
        next(row for row in rows if row["group"] == 1.0)["group"] = float("nan")
        return rows

    _edit_window_rows(monkeypatch, float_labels_with_nan)
    outcome = _run_window_frame_outcome(units={"a": A6, "b": B6})
    assert (outcome.code, outcome.context["reason"]) == (
        "source.frame.switchback.missingness",
        "null_group",
    )


def test_window_law_omitted_allocation_refuses_plan_before_group_column_is_read(monkeypatch):
    _edit_window_rows(
        monkeypatch,
        lambda rows: [{k: v for k, v in row.items() if k != "group"} for row in rows],
    )
    outcome = _run_window_frame_outcome(units={"a": A6, "b": B6}, interaction="sequential")
    assert (outcome.code, outcome.context["reason"]) == (
        "source.frame.switchback.plan",
        "unsupported_inference",
    )


def test_omitted_window_allocation_serializes_like_the_explicit_one():
    units = {"a": A6, "b": B6}
    omitted, _ = _frame_experiment(units, probability=0.8)
    explicit, _ = _frame_experiment(
        units, probability=0.8, allocation={"control": 1 - 0.8, "treatment": 0.8}
    )
    assert omitted.to_json() == explicit.to_json()


def test_declared_allocation_defect_refuses_before_the_group_column_is_read(monkeypatch):
    _edit_window_rows(
        monkeypatch,
        lambda rows: [{k: v for k, v in row.items() if k != "group"} for row in rows],
    )
    outcome = _run_window_frame_outcome(
        units={"a": A6, "b": B6},
        probability=0.5,
        allocation={"control": 0.2, "treatment": 0.8},
    )
    assert (outcome.code, outcome.context["reason"]) == (
        "source.frame.switchback.identification",
        "unequal_allocation",
    )


def test_ratio_pilot_is_refused_only_when_no_unit_has_a_treated_denominator():
    def pilot(*idle):
        experiment, reader = _frame_experiment(
            {"a": A6, "b": B6},
            independence_unit="unit_cycle",
            metrics=("orders_per_session",),
            sessions_zero=tuple((unit, True) for unit in idle),
        )
        return planning_baseline(experiment, reader, "orders_per_session")

    assert isinstance(pilot("a"), SwitchbackWindowBaseline)
    with pytest.raises(CodedError) as caught:
        pilot("a", "b")
    assert (caught.value.code, caught.value.context["reason"]) == (
        "source.frame.switchback.metric",
        "zero_denominator",
    )


def test_ratio_pilot_plans_from_its_linearized_spreads():
    baseline = _window_pilot_baseline(
        units={"a": A6, "b": B6}, independence_unit="unit_cycle", metric="orders_per_session"
    )
    assert isinstance(baseline, SwitchbackWindowBaseline)
    assert baseline.windows_per_unit == 6
    # Sessions are 2 in every window, so each contribution is (orders - mean) / 2 and the
    # orders spreads 10/3 (df 3) and 4/5 (df 5) scale by 1/4.
    assert (baseline.sd_treated, baseline.sd_control) == pytest.approx(
        (
            math.sqrt(_pilot_variance_bound(5 / 6, 3)),
            math.sqrt(_pilot_variance_bound(1 / 5, 5)),
        ),
        rel=1e-12,
    )


def test_unit_left_out_of_the_pilot_leaves_the_spreads_unchanged():
    with_excluded = _window_pilot_baseline(
        units={"a": A6, "b": B_ONE}, independence_unit="unit_cycle"
    )
    alone = _window_pilot_baseline(units={"a": A6}, independence_unit="unit_cycle")
    assert (with_excluded.sd_treated, with_excluded.sd_control) == pytest.approx(
        (alone.sd_treated, alone.sd_control), rel=1e-12
    )
    assert with_excluded.windows_per_unit == 6


# Three labelled arms; A is the control. Each unit's labels rotate through the pattern at its
# own offset, and each arm adds its own lift to the outcome.
_ARMS_PATTERN = ("A", "B", "C", "A", "B", "A", "C", "B", "A", "A", "B", "C")
_LIFT = {"A": 0.0, "B": 1.5, "C": -0.8}
_THREE_ARM_PROBABILITY = {"B": 0.3, "C": 0.3}
_PAIR_METRICS = ("orders", "orders_per_session", "orders_adj")
_PAIR_KINDS = ("total", "ratio", "forecast_adjusted")


def _labelled_units(units=8, cycles=12):
    labelled = {}
    for unit in range(units):
        arms = tuple(_ARMS_PATTERN[(unit + cycle) % len(_ARMS_PATTERN)] for cycle in range(cycles))
        orders = tuple(
            10.0 + unit % 3 + _LIFT[arm] + 0.25 * (cycle % 4) for cycle, arm in enumerate(arms)
        )
        labelled[f"u{unit}"] = (arms, orders)
    return labelled


def _pre_rows(entries):
    """Forecast rows for (unit, position, cycle) entries; the covariate follows the original cycle."""
    return [
        {
            "unit": unit,
            "cycle": position,
            "period": 0,
            "pre": _covariate(unit, cycle),
            "forecast_at": datetime.date(2026, 1, 1),
            "assigned_at": datetime.date(2026, 1, 2),
        }
        for unit, position, cycle in entries
    ]


def _pair_units(units, arm):
    """The two-arm frame for control A against *arm*: that pair's windows, cycles renumbered."""
    pair, entries = {}, []
    for unit, (arms, orders) in units.items():
        kept = [cycle for cycle, label in enumerate(arms) if label in ("A", arm)]
        pair[unit] = (tuple(arms[c] for c in kept), tuple(orders[c] for c in kept))
        entries.extend((unit, position, cycle) for position, cycle in enumerate(kept))
    return pair, _pre_rows(entries)


def _pair_probability(arm):
    """Conditional probability that a window in the A-versus-*arm* pair is treated."""
    control = 1 - sum(_THREE_ARM_PROBABILITY.values())
    return _THREE_ARM_PROBABILITY[arm] / (_THREE_ARM_PROBABILITY[arm] + control)


def _three_arm_rows(units, **frame):
    """Readout rows keyed by (arm, metric) for the three-arm frame."""
    forecasts = _pre_rows(
        (unit, cycle, cycle) for unit, (arms, _) in units.items() for cycle in range(len(arms))
    )
    experiment, resolver = _frame_experiment(
        units,
        metrics=_PAIR_METRICS,
        probability=_THREE_ARM_PROBABILITY,
        control_group="A",
        forecast_rows=forecasts,
        **frame,
    )
    return {(row.treatment_group, row.metric): row for row in view_readout(experiment, resolver)}


def _pair_rows(units, arm, **frame):
    """Readout rows keyed by metric for the two-arm frame of control A against *arm*."""
    pair, forecasts = _pair_units(units, arm)
    experiment, resolver = _frame_experiment(
        pair,
        metrics=_PAIR_METRICS,
        probability=_pair_probability(arm),
        control_group="A",
        forecast_rows=forecasts,
        **frame,
    )
    return {row.metric: row for row in view_readout(experiment, resolver)}


def _assert_pair_matches(multi_row, pair_row):
    assert multi_row.estimate is not None and pair_row.estimate is not None
    assert multi_row.estimate.value == pytest.approx(pair_row.estimate.value, rel=1e-12)
    assert multi_row.standard_error == pytest.approx(pair_row.standard_error, rel=1e-12)
    assert multi_row.dof == pytest.approx(pair_row.dof, rel=1e-12)
    assert contrast_p_value(multi_row) == pytest.approx(contrast_p_value(pair_row), rel=1e-12)


_CLOCK = {
    "calendar": SwitchbackCalendar(
        start=datetime.datetime(2026, 3, 2, tzinfo=datetime.UTC),
        step=datetime.timedelta(hours=1),
    ),
    "timestamp": "at",
    "step": None,
    "with_schedule": True,
}


@pytest.mark.parametrize("arm", ["B", "C"])
def test_window_welch_pair_equals_two_arm_window_frame(arm):
    units = _labelled_units()
    multi, pair = _three_arm_rows(units), _pair_rows(units, arm)
    _assert_pair_matches(multi[(arm, "orders")], pair["orders"])


@pytest.mark.parametrize("arm", ["B", "C"])
def test_window_ratio_pair_equals_two_arm_window_frame(arm):
    # One unit has no denominator in the arm, so its own ratio is undefined; the pair keeps an
    # estimate because the denominator is judged for the units combined.
    units, idle = _labelled_units(), {"sessions_zero": (("u0", arm),)}
    multi, pair = _three_arm_rows(units, **idle), _pair_rows(units, arm, **idle)
    _assert_pair_matches(multi[(arm, "orders_per_session")], pair["orders_per_session"])


@pytest.mark.parametrize("arm", ["B", "C"])
def test_window_cuped_pair_equals_two_arm_window_frame(arm):
    units = _labelled_units()
    multi, pair = _three_arm_rows(units), _pair_rows(units, arm)
    _assert_pair_matches(multi[(arm, "orders_adj")], pair["orders_adj"])


@pytest.mark.parametrize("arm", ["B", "C"])
def test_window_clock_time_pair_equals_two_arm_window_frame(arm):
    units = _labelled_units()
    multi, pair = _three_arm_rows(units, **_CLOCK), _pair_rows(units, arm, **_CLOCK)
    _assert_pair_matches(multi[(arm, "orders")], pair["orders"])


def _unreadable_periods(frame):
    """Blank the group of every period-0 row, so a read of the frame cannot succeed."""
    return frame.with_columns(
        pl.when(pl.col("period") == 0)
        .then(pl.lit(None, dtype=pl.String))
        .otherwise(pl.col("group"))
        .alias("group")
    )


def _window_warnings(arms):
    orders = tuple(10.0 + _LIFT[arm] + 0.25 * (i % 4) for i, arm in enumerate(arms))
    experiment, resolver = _frame_experiment(
        {"u0": (tuple(arms), orders)}, probability=_THREE_ARM_PROBABILITY, control_group="A"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        view_readout(experiment, resolver)
    return {
        message.code: message.context
        for message in (item.message for item in caught)
        if isinstance(message, IncrementWarning) and message.code.startswith("readouts.switchback.")
    }


def test_window_warning_names_the_thinnest_estimated_pair():
    # B has one window, so its pair keeps none: the warning reports C, the thin estimated arm,
    # and no unit is left out of C's pair.
    assert _window_warnings(["B"] + ["A", "C"] * 24 + ["A"]) == {
        "readouts.switchback.few_minority_windows": {
            "minority_arm": "C",
            "retained_windows": 24,
            "threshold": 40,
        }
    }
    # B's pair is plentiful; C, with 15 windows, is the pair to warn about.
    assert _window_warnings((["A"] * 10 + ["B"] * 9 + ["C"]) * 15) == {
        "readouts.switchback.few_minority_windows": {
            "minority_arm": "C",
            "retained_windows": 15,
            "threshold": 40,
        }
    }


def test_too_few_windows_to_adjust_leaves_only_that_pair_unavailable():
    # The only unit keeps two C windows: enough for the plain and ratio contrasts, too few for a
    # lone unit to fit the forecast adjustment in that arm. The run reports this one pair and
    # analyses the rest.
    arms, orders = _labelled_units(units=1)["u0"]
    first_c = arms.index("C")
    rows = _three_arm_rows(
        {"u0": (tuple("A" if i == first_c else a for i, a in enumerate(arms)), orders)}
    )
    assert set(rows) == {(arm, metric) for arm in ("B", "C") for metric in _PAIR_METRICS}
    unavailable = rows[("C", "orders_adj")]
    assert unavailable.estimate is None
    assert unavailable.failure_context["reason"] == "insufficient_replicates"
    for key, row in rows.items():
        if key != ("C", "orders_adj"):
            assert row.estimate is not None and row.sampling_available, key


@pytest.mark.parametrize(("dropped", "unavailable"), [("C", ("C",)), ("A", ("B", "C"))])
def test_unobserved_arm_makes_only_its_window_pair_unavailable(dropped, unavailable):
    units = _labelled_units()
    cycle = list(units["u0"][0]).index(dropped)
    multi = _three_arm_rows(units, with_schedule=True, missing_windows=(("u0", cycle),))
    for arm in ("B", "C"):
        row = multi[(arm, "orders")]
        if arm in unavailable:
            assert row.estimate is None
            control = 1 - sum(_THREE_ARM_PROBABILITY.values())
            conditional = _THREE_ARM_PROBABILITY[arm] / (_THREE_ARM_PROBABILITY[arm] + control)
            assert row.treatment_probability == pytest.approx(conditional)
            assert row.failure_code == "source.frame.switchback.response_unobserved"
            assert row.failure_context["arm"] == dropped
        else:
            pair = _pair_rows(units, arm, with_schedule=True)
            _assert_pair_matches(row, pair["orders"])


def _three_arm_experiment(units, *, probability=_THREE_ARM_PROBABILITY):
    forecasts = _pre_rows(
        (unit, cycle, cycle) for unit, (arms, _) in units.items() for cycle in range(len(arms))
    )
    return _frame_experiment(
        units,
        metrics=_PAIR_METRICS,
        probability=probability,
        control_group="A",
        forecast_rows=forecasts,
    )


def _lone_c_units():
    units = {
        unit: (tuple("B" if arm == "C" else arm for arm in arms), orders)
        for unit, (arms, orders) in _labelled_units().items()
    }
    units["lone"] = (
        ("A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "C", "A"),
        tuple(10.0 + cycle % 4 for cycle in range(12)),
    )
    return units


def _shared_units():
    return {
        f"s{unit}": (_ARMS_PATTERN, tuple(float(unit + cycle % 3) for cycle in range(12)))
        for unit in range(8)
    }


def test_arm_with_one_window_refuses_with_the_schedule_reason_and_keeps_the_other_pair():
    rows = {
        (row.treatment_group, row.metric): row
        for row in view_readout(*_three_arm_experiment(_lone_c_units()))
    }
    unavailable = rows[("C", "orders")]
    assert unavailable.estimate is None
    assert unavailable.failure_code == "source.frame.switchback.schedule"
    assert unavailable.failure_context["reason"] == "insufficient_windows_per_arm"
    assert rows[("B", "orders")].estimate is not None


@pytest.mark.parametrize("independence", ["unit_cycle", "shared_block"])
def test_pair_no_unit_supports_reports_zero_analysed_units(independence):
    # Every unit runs C once, so no unit can enter C's pair.
    arms = ("A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "C", "A")
    units = {
        f"u{unit}": (arms, tuple(float(unit + cycle % 3) for cycle in range(12)))
        for unit in range(3)
    }
    rows = _three_arm_rows(units, independence_unit=independence)
    row = rows[("C", "orders")]
    assert row.failure_context["reason"] == "insufficient_windows_per_arm"
    assert (row.n_units, row.n_cycles, row.excluded_units) == (0, 0, 3)
    assert ContrastResult.model_validate_json(row.model_dump_json()) == row
    estimated = rows[("B", "orders")]
    assert estimated.n_units == 3
    with pytest.raises(CodedError) as caught:
        ContrastResult.model_validate({**estimated.model_dump(), "n_units": 0, "n_cycles": 0})
    assert caught.value.code == "estimation.contrast.replication_counts"


@pytest.mark.parametrize("independence", ["unit_cycle", "shared_block"])
def test_missing_forecast_in_one_arms_window_leaves_the_other_pair_estimable(independence):
    units = _shared_units() if independence == "shared_block" else _labelled_units()
    unit = next(iter(units))
    gap = units[unit][0].index("C")
    forecasts = [
        {**row, "pre": None} if (row["unit"], row["cycle"]) == (unit, gap) else row
        for row in _pre_rows(
            (name, cycle, cycle) for name, (arms, _) in units.items() for cycle in range(len(arms))
        )
    ]
    experiment, resolver = _frame_experiment(
        units,
        metrics=_PAIR_METRICS,
        probability=_THREE_ARM_PROBABILITY,
        control_group="A",
        forecast_rows=forecasts,
        independence_unit=independence,
    )
    rows = {
        row.treatment_group: row
        for row in view_readout(experiment, resolver)
        if row.metric == "orders_adj"
    }
    assert rows["C"].estimate is None
    context = rows["C"].failure_context
    assert (context["reason"], context["missing_count"]) == ("missing_forecast", 1)
    assert tuple(context["first_missing_key"]) == (unit, gap, 0)
    # B's pair never reads the gap, so it equals its own two-arm analysis.
    _assert_pair_matches(
        rows["B"], _pair_rows(units, "B", independence_unit=independence)["orders_adj"]
    )


@pytest.mark.parametrize("independence", ["unit_cycle", "shared_block"])
@pytest.mark.parametrize("arm", ["B", "C"])
def test_window_pair_counts_match_two_arm_window_frame(arm, independence):
    units = _shared_units() if independence == "shared_block" else _labelled_units()
    multi = _three_arm_rows(units, independence_unit=independence)[(arm, "orders")]
    pair = _pair_rows(units, arm, independence_unit=independence)["orders"]
    counts = ("n_units", "treated_windows", "control_windows", "excluded_units")
    assert [getattr(multi, name) for name in counts] == [getattr(pair, name) for name in counts]
    _assert_pair_matches(multi, pair)


def test_several_arm_window_law_is_runnable_and_estimates_on_the_frame_route():
    from increment import run
    from increment.kernel.resolver import runnable

    experiment, resolver = _frame_experiment(
        _labelled_units(units=4, cycles=112),
        metrics=("orders",),
        probability={"B": 0.2, "C": 0.2},
        control_group="A",
    )
    preflight = runnable(experiment, "orders")["switchback.contrast"].static_refusals
    assert not preflight
    result = run(experiment, resolver)
    assert len(result.effects) == 2
    assert all(effect is not None for effect in result.effects)


@pytest.mark.parametrize("independence_unit", ["unit_cycle", "shared_block"])
def test_several_arm_window_planning_plans_each_arm_from_its_own_pair(independence_unit):
    units = _shared_units() if independence_unit == "shared_block" else _labelled_units()
    forecasts = _pre_rows(
        (unit, cycle, cycle) for unit, (arms, _) in units.items() for cycle in range(len(arms))
    )
    experiment, resolver = _frame_experiment(
        units,
        independence_unit=independence_unit,
        metrics=_PAIR_METRICS,
        probability=_THREE_ARM_PROBABILITY,
        control_group="A",
        forecast_rows=forecasts,
    )
    baseline = planning_baseline(experiment, resolver, "orders")
    assert isinstance(baseline, SwitchbackWindowBaseline)
    assert baseline.windows_per_unit == (None if independence_unit == "shared_block" else 12)
    for arm in ("B", "C"):
        pair, pair_forecasts = _pair_units(units, arm)
        pair_experiment, pair_resolver = _frame_experiment(
            pair,
            independence_unit=independence_unit,
            metrics=("orders",),
            probability=_pair_probability(arm),
            control_group="A",
            forecast_rows=pair_forecasts,
        )
        pair_baseline = planning_baseline(pair_experiment, pair_resolver, "orders")
        assert isinstance(pair_baseline, SwitchbackWindowBaseline)
        assert isinstance(baseline.sd_treated, dict)
        assert isinstance(baseline.sd_control, dict)
        assert isinstance(baseline.mean_control, dict)
        assert baseline.sd_treated[arm] == pytest.approx(pair_baseline.sd_treated, rel=1e-12)
        assert baseline.sd_control[arm] == pytest.approx(pair_baseline.sd_control, rel=1e-12)
        assert baseline.mean_control[arm] == pytest.approx(pair_baseline.mean_control, rel=1e-12)


def test_window_probabilities_exist_only_for_a_per_arm_window_law():
    window = SwitchbackWindow(washout_steps=1, observation_steps=3)
    scalar = SwitchbackAssignment(
        sequence=BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle"),
        window=window,
    )
    per_arm = SwitchbackAssignment(
        sequence=BernoulliWindowOrder(
            probability_treated={"B": 0.3, "C": 0.3}, independence_unit="unit_cycle"
        ),
        window=window,
    )
    assert scalar.window_probabilities is None
    assert per_arm.window_probabilities == {"B": 0.3, "C": 0.3}


def _thin_units(units=400):
    """Three windows per unit, one per arm: no pair reaches two windows in each arm."""
    patterns = (("A", "B", "C"), ("B", "C", "A"), ("C", "A", "B"))
    return {
        f"u{unit}": (
            patterns[unit % 3],
            tuple(10.0 + unit % 5 + 0.25 * cycle for cycle in range(3)),
        )
        for unit in range(units)
    }


def test_thin_several_arm_pairs_keep_the_conditional_probability_and_pass_integrity():
    units = _thin_units()
    forecasts = _pre_rows(
        (unit, cycle, cycle) for unit, (arms, _) in units.items() for cycle in range(len(arms))
    )
    experiment, resolver = _frame_experiment(
        units,
        metrics=_PAIR_METRICS,
        probability=_THREE_ARM_PROBABILITY,
        control_group="A",
        forecast_rows=forecasts,
    )
    results = view_readout(experiment, resolver)
    rows = {(row.treatment_group, row.metric): row for row in results}
    (scope,) = results.metadata.scope.by_source.values()
    for arm in ("B", "C"):
        row = rows[(arm, "orders")]
        assert row.failure_code == "source.frame.switchback.schedule"
        assert row.treatment_probability == pytest.approx(3 / 7, rel=1e-12)
    assert {integrity.status.value for integrity in scope.integrity} == {"not_rejected"}
