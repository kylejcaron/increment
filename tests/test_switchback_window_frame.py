"""Per-window coin-flip switchbacks on the frame route: admitted schedules and hand-derived estimates."""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass, field
from typing import Any

import polars as pl
import pytest
import scipy.stats

from increment import AnalysisPlan, MetricSpec, SwitchbackObservationSchedule, from_switchback_frame
from increment.declarations import Method
from increment.errors import CodedError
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


def _window_rows(units, *, window: SwitchbackWindow, discarded_factor=1, sessions_zero=()):
    """One row per logged step; washout and burn-out outcomes are scaled by ``discarded_factor``."""
    rows: list[dict[str, Any]] = []
    observed = range(window.washout_steps, window.washout_steps + window.observation_steps)
    for unit, (arms, orders) in units.items():
        for cycle, (treated, y) in enumerate(zip(arms, orders, strict=True)):
            for step in range(window.steps_per_period):
                outcome = float(y if step in observed else y * discarded_factor)
                rows.append(
                    {
                        "unit": unit,
                        "cycle": cycle,
                        "period": 0,
                        "step": step,
                        "group": "treatment" if treated else "control",
                        "orders": outcome,
                        "revenue": outcome,
                        "sessions": 0 if (unit, treated) in sessions_zero else 2,
                    }
                )
    return rows


def _forecast_rows(units):
    return [
        {
            "unit": unit,
            "cycle": cycle,
            "period": 0,
            "pre": float(cycle % 3),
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
            row = {"unit": unit, "cycle": cycle, "group": "treatment" if treated else "control"}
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
    forecasts = _forecast_rows(units) if "orders_adj" in metrics and with_forecasts else None
    rows = _name_roles(
        _window_rows(
            units, window=window, discarded_factor=discarded_factor, sessions_zero=sessions_zero
        ),
        period=period,
        step=step,
        extra=extra_columns,
    )
    experiment, resolver = from_switchback_frame(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period=period,
        step=step,
        timestamp=timestamp,
        group="group",
        metrics=specs,
        identification=Randomized(control_group="control", allocation=allocation),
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
    # Forecast adjustment needs three treated and three control windows per series; B6 has 3/3.
    forecast = _run_window_frame({"b": B6}, metrics=("orders_adj",))["orders_adj"]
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
