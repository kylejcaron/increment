"""The several-arm switchback simulation computes what the shipped analysis computes.

``calibration.switchback_multiple_arms`` holds vectorised float64 copies of the shipped contrasts.
Each copy must reproduce the shipped route on one draw to a relative tolerance of 1e-9, and the
module must still draw the committed records.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from calibration.switchback_multiple_arms import (
    GRID,
    SCHEDULES,
    UNIT_MEAN,
    WINDOW_SCHEDULES,
    WINDOW_STEPS,
    _arm_and_control_levels,
    arm_contrast,
    arm_contrast_forecast,
    arm_contrast_percent,
    arm_contrast_ratio,
    draw_schedule,
    draw_window_labels,
    main,
    run_cell,
    simulate_metric_outcomes,
    window_arm_contrast,
)
from calibration.switchback_multiple_arms_summary import load_summary, summarize_record
from increment import Method, from_switchback_frame
from increment.estimation.results import (
    JointContrastReference,
    RelativeConfidenceSet,
    contrast_p_value,
)
from increment.frame import MetricSpec
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.semantics.design import Randomized
from increment.semantics.models import AnalysisPlan
from tests.analysis_factory import contrast_rows, view_readout

PROTOCOLS = Path(__file__).resolve().parents[2] / "calibration" / "protocols"
REL = 1e-9
EFFECTS = {"A": 0.0, "B": 2.0, "C": -1.0, "D": 0.5, "E": -0.5}
_TOTAL = MetricSpec(name="y", type="mean", value_column="outcome")
_RATIO = MetricSpec(name="y", type="ratio", numerator="numerator", denominator="denominator")
_FORECAST = MetricSpec(
    name="y",
    type="mean",
    value_column="outcome",
    decision_method=Method.cuped(covariates="forecast"),
)
_METRICS = {
    "total": _TOTAL,
    "ratio": _RATIO,
    "forecast_adjusted": _FORECAST,
    "percent_lift": _TOTAL,
}
# Each schedule and grain runs one alternative, so every metric kind meets all three.
_ALTERNATIVES = ("two-sided", "greater", "less")
_FIXED_DESIGNS = [
    pytest.param(
        schedule,
        shared,
        _ALTERNATIVES[(i + shared) % 3],
        id=f"{schedule}-{'shared_block' if shared else 'unit_cycle'}",
    )
    for i, schedule in enumerate(SCHEDULES)
    for shared in (False, True)
]


def _shipped_rows(labels, columns, metric_kind, *, sequence, allocation, steps, alternative):
    """The shipped dataframe route's contrast row for every arm against control A, by arm.

    ``labels`` is one draw shaped ``(units, cycles, periods)`` and each column holds ``steps``
    values per period.
    """
    units, cycles, periods = labels.shape
    values = {name: columns[name][0].reshape(units, cycles, periods, steps) for name in columns}
    forecast = values.pop("forecast", None)
    index = [(u, c, p) for u in range(units) for c in range(cycles) for p in range(periods)]
    rows = [
        {
            "unit": f"u{u}",
            "cycle": c,
            "period": p,
            "step": step,
            "group": str(labels[u, c, p]),
            **{name: float(column[u, c, p, step]) for name, column in values.items()},
        }
        for u, c, p in index
        for step in range(steps)
    ]
    forecasts = None
    if forecast is not None:
        forecasts = pl.DataFrame(
            [
                {
                    "unit": f"u{u}",
                    "cycle": c,
                    "period": p,
                    "forecast": float(forecast[u, c, p].mean()),
                    "forecast_at": date(2025, 1, 1),
                    "assigned_at": date(2025, 1, 2),
                }
                for u, c, p in index
            ]
        )
    experiment, reader = from_switchback_frame(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics=[_METRICS[metric_kind]],
        identification=Randomized(control_group="A", allocation=allocation),
        assignment=SwitchbackAssignment(
            periods_per_cycle=periods,
            sequence=sequence,
            window=SwitchbackWindow(washout_steps=0, observation_steps=steps, carryover_order=0),
        ),
        plan=AnalysisPlan(alpha=0.05, alternative=alternative, primary=("y",)),
        pre_assignment_forecasts=forecasts,
    )
    with reader:
        return {row.treatment_group: row for row in contrast_rows(view_readout(experiment, reader))}


def _fixed_rows(schedule, labels, columns, metric_kind, *, shared, alternative):
    counts = SCHEDULES[schedule]
    return _shipped_rows(
        labels[0],
        columns,
        metric_kind,
        sequence=FixedCountOrder(
            treated_periods={arm: count for arm, count in counts.items() if arm != "A"},
            independence_unit="shared_block" if shared else "unit_cycle",
        ),
        allocation={arm: count / sum(counts.values()) for arm, count in counts.items()},
        steps=1,
        alternative=alternative,
    )


def _assert_same(row, ours):
    assert float(row.estimate.value) == pytest.approx(ours.point[0], rel=REL)
    assert float(row.standard_error) == pytest.approx(ours.se[0], rel=REL)
    assert float(row.dof) == pytest.approx(ours.dof[0], rel=REL)
    assert contrast_p_value(row) == pytest.approx(ours.p[0], rel=REL)


def _reason(row):
    return (row.failure_context or {}).get("reason")


@pytest.mark.integration
@pytest.mark.grid("Each metric kind on each schedule and grain: every arm against control A.")
@pytest.mark.parametrize("metric_kind", list(_METRICS))
@pytest.mark.parametrize(("schedule", "shared", "alternative"), _FIXED_DESIGNS)
def test_fixed_count_contrasts_match_the_shipped_route(schedule, shared, alternative, metric_kind):
    counts = SCHEDULES[schedule]
    rng = np.random.default_rng(3)
    labels = draw_schedule(rng, reps=1, units=4, cycles=28, counts=counts, shared=shared)
    columns = simulate_metric_outcomes(
        rng, labels, metric_kind=metric_kind, effects=EFFECTS, rho=0.5, carryover=0.5
    )
    level = columns.pop("level", None)
    assert (level is not None) == (metric_kind == "percent_lift")
    rows = _fixed_rows(
        schedule, labels, columns, metric_kind, shared=shared, alternative=alternative
    )
    arms = [arm for arm in counts if arm != "A"]
    assert set(rows) == set(arms)
    for arm in arms:
        options = {"shared": shared, "alternative": alternative}
        if metric_kind == "percent_lift":
            lift = arm_contrast_percent(
                labels, columns["outcome"], arm, "A", alpha=0.05 / len(arms), **options
            )
            assert lift.bounded[0]
            assert float(rows[arm].lift.value) == pytest.approx(lift.point[0], rel=REL)
            shown = rows[arm].relative_confidence_set.estimate()
            assert float(shown.lb) == pytest.approx(lift.lower[0], rel=REL)
            assert float(shown.ub) == pytest.approx(lift.upper[0], rel=REL)
            continue
        if metric_kind == "ratio":
            ours = arm_contrast_ratio(
                labels,
                columns["numerator"],
                columns["denominator"],
                arm,
                "A",
                level=0.05 / len(arms),
                **options,
            )
        elif metric_kind == "forecast_adjusted":
            ours = arm_contrast_forecast(
                labels, columns["outcome"], columns["forecast"], arm, "A", **options
            )
        else:
            ours = arm_contrast(labels, columns["outcome"], arm, "A", **options)
        _assert_same(rows[arm], ours)


@pytest.mark.integration
@pytest.mark.parametrize("shared", [False, True])
def test_weak_ratio_denominators_are_refused_as_the_shipped_route_refuses_them(shared):
    schedule = "K4_A1_B1_C1_D1"
    reps, units, cycles = 8, 4, 28
    rng = np.random.default_rng(22)
    labels = draw_schedule(
        rng, reps=reps, units=units, cycles=cycles, counts=SCHEDULES[schedule], shared=shared
    )
    columns = simulate_metric_outcomes(
        rng, labels, metric_kind="ratio", effects=EFFECTS, rho=0.5, carryover=0.5
    )
    # Scale each replicate's numerator and denominator so the arms' mean denominators straddle
    # the refusal threshold: a relative variance is about CV^2 / n over n replicates, so 4 units
    # need a mild 1-or-2 split and 28 shared cycles a rare 1000-fold one.
    row_shape = (reps, 1, cycles, 1) if shared else (reps, units, 1, 1)
    rare, common = (0.02, 1000.0) if shared else (0.5, 2.0)
    scale = np.where(rng.random(row_shape) < rare, common, 1.0)
    columns = {name: column * scale for name, column in columns.items()}
    ours = {
        arm: arm_contrast_ratio(
            labels,
            columns["numerator"],
            columns["denominator"],
            arm,
            "A",
            shared=shared,
            alternative="two-sided",
            level=0.05 / 3,
        )
        for arm in ("B", "C", "D")
    }
    fired = []
    for r in range(reps):
        draw = {name: column[r : r + 1] for name, column in columns.items()}
        rows = _fixed_rows(
            schedule, labels[r : r + 1], draw, "ratio", shared=shared, alternative="two-sided"
        )
        for arm, contrast in ours.items():
            shipped = _reason(rows[arm]) == "weak_denominator"
            assert shipped == bool(contrast.refused[r]), (arm, r)
            fired.append(shipped)
    assert any(fired) and not all(fired)


@pytest.mark.integration
@pytest.mark.parametrize("alternative", _ALTERNATIVES)
@pytest.mark.parametrize(
    ("offset", "expected"),
    [
        (0.0, {"bounded", "one_sided"}),
        (-UNIT_MEAN, {"disconnected", "all_real", "empty", "one_sided"}),
    ],
)
def test_percent_lift_sets_hold_the_values_the_shipped_sets_hold(alternative, offset, expected):
    """Bounded and unbounded sets alike; an outcome centred near zero makes the unbounded ones."""
    rng = np.random.default_rng(29)
    labels = draw_schedule(
        rng, reps=100, units=4, cycles=14, counts=SCHEDULES["K4_A1_B1_C1_D1"], shared=False
    )
    outcome = (
        offset
        + (
            simulate_metric_outcomes(
                rng, labels, metric_kind="total", effects=EFFECTS, rho=0.5, carryover=0.5
            )["outcome"]
        )
    )
    alpha = 0.05 / 3
    ours = arm_contrast_percent(
        labels, outcome, "B", "A", shared=False, alternative=alternative, alpha=alpha
    )
    y_arm, y_control = _arm_and_control_levels(outcome, labels, "B", "A", shared=False)
    x = y_arm - y_control
    n = x.shape[-1]
    seen = set()
    for r in range(len(x)):
        shipped = RelativeConfidenceSet(
            reference=JointContrastReference(
                a=float(x[r].mean()),
                c=float(y_control[r].mean()),
                var_a=float(x[r].var(ddof=1) / n),
                var_c=float(y_control[r].var(ddof=1) / n),
                cov_ac=float(np.cov(x[r], y_control[r])[0, 1] / n),
                kind="t",
                df=float(n - 1),
            ),
            alpha=alpha,
            alternative=alternative,
        )
        seen.add(shipped.geometry)
        if shipped.geometry == "unavailable":
            continue
        for theta in (0.0, 0.02, -0.02, 1000.0):
            assert bool(ours.contains(theta)[r]) == shipped.contains(theta), (r, theta)
    assert seen & expected


def _relabel_after(labels, arm, keep, units):
    """Give the control every ``arm`` window after the first ``keep`` in each of ``units``."""
    out = labels.copy()
    for unit in units:
        windows = out[0, unit].reshape(-1)
        windows[np.flatnonzero(windows == arm)[keep:]] = "A"
        out[0, unit] = windows.reshape(out.shape[2:])
    return out


@pytest.mark.integration
@pytest.mark.filterwarnings("ignore::increment.errors.IncrementWarning")
@pytest.mark.parametrize(
    ("schedule", "alternative", "thin_units", "refused"),
    [
        pytest.param("J2", "two-sided", (), set(), id="two-arms"),
        pytest.param("J3", "greater", (), set(), id="three-arms"),
        pytest.param("J4", "less", (), set(), id="four-arms"),
        pytest.param("J2", "two-sided", (0,), set(), id="one-unit-drops-out"),
        pytest.param("J2", "two-sided", range(4), {"B"}, id="no-unit-left"),
    ],
)
def test_window_contrasts_match_the_shipped_route(schedule, alternative, thin_units, refused):
    """Per-window coin flips; a unit with one window of an arm drops out of that comparison."""
    probabilities = WINDOW_SCHEDULES[schedule]
    rng = np.random.default_rng(31)
    labels = draw_window_labels(
        rng, reps=1, units=4, cycles=14, probabilities=probabilities, control="A"
    )
    labels = _relabel_after(labels, "B", 1, thin_units)
    columns = simulate_metric_outcomes(
        rng,
        np.repeat(labels, WINDOW_STEPS, axis=-1),
        metric_kind="total",
        effects=EFFECTS,
        rho=0.5,
        carryover=0.5,
    )
    # The shipped route totals a window's steps; the campaign reads their mean.
    rows = _shipped_rows(
        labels.reshape(4, -1, 1),
        {"outcome": columns["outcome"] / WINDOW_STEPS},
        "total",
        sequence=BernoulliWindowOrder(
            probability_treated=dict(probabilities), independence_unit="unit_cycle"
        ),
        allocation={"A": 1 - sum(probabilities.values()), **probabilities},
        steps=WINDOW_STEPS,
        alternative=alternative,
    )
    assert set(rows) == set(probabilities)
    for arm, row in rows.items():
        ours = window_arm_contrast(labels, columns["outcome"], arm, "A", alternative=alternative)
        assert bool(ours.refused[0]) == (arm in refused)
        if arm in refused:
            assert (ours.p[0], ours.available[0]) == (1.0, False)
            assert _reason(row) == "insufficient_windows_per_arm"
        else:
            _assert_same(row, ours)


@pytest.mark.parametrize(
    "path",
    sorted(PROTOCOLS.glob("switchback_multiple_arms_v3.*.summary.json.gz")),
    ids=lambda path: path.name.removeprefix("switchback_multiple_arms_v3.").split(".summary")[0],
)
def test_campaign_draws_the_committed_records_again(path):
    """One 5,000-draw record per summary: the seed, the draws and every count are unchanged."""
    committed = {record["cell"]: record for record in load_summary(path)["records"]}
    cell = next(
        cell
        for cell in GRID
        if cell.cell_id in committed
        and (cell.kind, cell.units, cell.cycles, cell.rho) == ("alternative", 4, 14, 0.5)
    )
    drawn = summarize_record(run_cell(cell, reps=5_000))
    expected = committed[cell.cell_id]
    assert drawn.pop("wall_seconds") >= 0
    assert drawn == {name: value for name, value in expected.items() if name != "wall_seconds"}


def test_campaign_refuses_to_overwrite_existing_records(tmp_path):
    (tmp_path / "records.jsonl").write_text("kept\n")
    with pytest.raises(FileExistsError):
        main(["--out", str(tmp_path), "--cells", "null K3 U4 C14 unit two-sided rho=0.5"])
    assert (tmp_path / "records.jsonl").read_text() == "kept\n"
