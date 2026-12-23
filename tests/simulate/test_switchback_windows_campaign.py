"""Float calibration estimators pinned to the exact per-window estimators, and cell coverage."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from calibration.switchback_windows import (
    RELATIVE_REASONS,
    draw,
    population,
    run_cell,
    window_difference_batch,
    window_forecast_adjusted_batch,
)
from increment.estimation.contrast import _ControlState, _percent_lift_fields
from increment.estimation.switchback_windows import (
    series_moments,
    window_control_moments,
    window_difference,
    window_forecast_adjusted,
)


def _fractions(x):
    return tuple(tuple(Fraction(float(v)) for v in row) for row in x)


def _fixed_draws(*, seed, reps, units, windows, p, shared):
    """Arms, outcomes and forecasts; every series keeps at least three windows per arm."""
    rng = np.random.default_rng(seed)
    pop = population(rng, units)
    arms, outcomes, forecasts = [], [], []
    while len(arms) < reps:
        d = draw(rng, pop, reps=reps, windows=windows, p=p, rho=0.95, shared=shared)
        treated = d.arms.sum(axis=2)
        valid = np.minimum(treated, windows - treated).min(axis=1) >= 3
        for r in np.flatnonzero(valid):
            if len(arms) == reps:
                break
            arms.append(d.arms[r])
            outcomes.append(d.outcomes[r])
            forecasts.append(d.forecasts[r])
    return np.array(arms), np.array(outcomes), np.array(forecasts)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("p", [0.5, 0.8])
def test_float_estimators_match_exact_estimators_on_fixed_inputs(shared, p):
    arms, y, f = _fixed_draws(seed=3, reps=3, units=3, windows=24, p=p, shared=shared)
    difference = window_difference_batch(arms, y)
    adjusted = window_forecast_adjusted_batch(arms, y, f)
    for r in range(3):
        exact, exact_adjusted = _exact_on_kept(arms[r], y[r], f[r])
        assert exact.center is not None and exact_adjusted.center is not None
        assert (difference.point[r], difference.se[r], difference.dof[r]) == pytest.approx(
            (float(exact.center), exact.se, exact.dof), rel=1e-9
        )
        assert (adjusted.point[r], adjusted.se[r], adjusted.dof[r]) == pytest.approx(
            (float(exact_adjusted.center), exact_adjusted.se, exact_adjusted.dof), rel=1e-9
        )
        _assert_relative_matches(difference, r, _exact_relative(arms[r], y[r], exact))
        assert not adjusted.relative_bounded[r]
        assert np.isnan(adjusted.relative_lower[r]) and np.isnan(adjusted.relative_upper[r])
        assert adjusted.relative_reason[r] == "unsupported_construction"


def _exact_on_kept(arms, y, f):
    """Exact estimators on the kept series (at least two windows per arm)."""
    treated = arms.sum(axis=1)
    keep = (treated >= 2) & (arms.shape[1] - treated >= 2)
    arms, y, f = arms[keep], y[keep], f[keep]
    difference = window_difference(
        tuple(
            series_moments(tuple(bool(v) for v in a), tuple(Fraction(float(v)) for v in row))
            for a, row in zip(arms, y, strict=True)
        )
    )
    adjusted = window_forecast_adjusted(
        tuple(tuple(bool(v) for v in a) for a in arms),
        _fractions(y),
        _fractions(f),
    )
    return difference, adjusted


def _kept_series(arms, y):
    """Exact moments of the kept series (at least two windows per arm)."""
    treated = arms.sum(axis=1)
    keep = (treated >= 2) & (arms.shape[1] - treated >= 2)
    return tuple(
        series_moments(tuple(bool(v) for v in a), tuple(Fraction(float(v)) for v in row))
        for a, row in zip(arms[keep], y[keep], strict=True)
    )


def _exact_relative(arms, y, difference):
    """The runtime's percent-lift row for one replicate, given its additive fit."""
    mean_c, var_a, var_c, cov_ac = window_control_moments(_kept_series(arms, y))
    return _percent_lift_fields(
        metric="outcome",
        control_group="control",
        alternative="two-sided",
        alpha=0.05,
        point=difference.point,
        control=_ControlState(
            level=float(mean_c), df=difference.dof, var_a=var_a, var_c=var_c, cov_ac=cov_ac
        ),
        no_test_reason="zero_standard_error" if var_a == 0 else None,
    )


def _assert_relative_matches(batch, r, exact_row):
    """Batch relative bounds, bounded flag and reason equal the runtime row's."""
    lift = exact_row["lift"]
    bounded = lift is not None and lift.lb is not None and lift.ub is not None
    assert bool(batch.relative_bounded[r]) == bounded
    if bounded:
        assert (batch.relative_lower[r], batch.relative_upper[r]) == pytest.approx(
            (lift.lb, lift.ub), rel=1e-9
        )
    assert batch.relative_reason[r] == (exact_row["relative_unavailable_reason"] or "")


def test_float_estimators_match_exact_estimators_with_dropped_units():
    arms = np.zeros((3, 3, 8), dtype=bool)
    arms[0, 0, 0] = True  # unit 0: one treated window, dropped
    arms[0, 1, :3] = True  # unit 1: three treated, kept
    arms[0, 2, ::2] = True  # unit 2: four treated, kept
    arms[1, 0, 0] = True  # unit 0: dropped again
    arms[1, 1, :2] = True  # unit 1: exactly two treated, kept
    arms[1, 2, ::2] = True  # unit 2: kept
    arms[2, 1, :2] = True  # unit 1: kept alone, so the forecast fit is refused
    rng = np.random.default_rng(5)
    y = rng.normal(50.0, 2.0, size=arms.shape)
    f = rng.normal(50.0, 2.0, size=arms.shape)
    difference = window_difference_batch(arms, y)
    adjusted = window_forecast_adjusted_batch(arms, y, f)
    for r in range(3):
        exact_difference, exact_adjusted = _exact_on_kept(arms[r], y[r], f[r])
        assert exact_difference.center is not None
        assert (difference.point[r], difference.se[r], difference.dof[r]) == pytest.approx(
            (float(exact_difference.center), exact_difference.se, exact_difference.dof), rel=1e-9
        )
        if r == 2:
            assert exact_adjusted.reason == "insufficient_replicates"
            assert not adjusted.available[r]
            continue
        assert exact_adjusted.center is not None
        assert (adjusted.point[r], adjusted.se[r], adjusted.dof[r]) == pytest.approx(
            (float(exact_adjusted.center), exact_adjusted.se, exact_adjusted.dof), rel=1e-9
        )


def test_zero_variance_control_withholds_relative_bounds():
    arms = np.zeros((1, 2, 8), dtype=bool)
    arms[..., ::2] = True
    y = np.where(arms, 60.0 + 3.0 * np.arange(8), 50.0)  # control constant, treated varies
    difference = window_difference_batch(arms, y)
    exact = window_difference(_kept_series(arms[0], y[0]))
    assert difference.available[0]
    exact_row = _exact_relative(arms[0], y[0], exact)
    assert exact_row["relative_unavailable_reason"] == "zero_variance"
    assert difference.relative_reason[0] == "zero_variance"
    assert not difference.relative_bounded[0]
    assert np.isnan(difference.relative_lower[0]) and np.isnan(difference.relative_upper[0])
    _assert_relative_matches(difference, 0, exact_row)


@pytest.mark.parametrize(
    ("control", "reason"),
    [
        (np.array([0.3, -0.1, 0.3, -0.1]), ""),
        (np.full(4, -5.0), "nonpositive_arm_mean"),
        (np.zeros(4), "zero_denominator"),
    ],
)
def test_hand_replicates_match_runtime_percent_lift(control, reason):
    arms = np.zeros((1, 2, 8), dtype=bool)
    arms[..., ::2] = True
    y = np.zeros((1, 2, 8))
    y[..., ::2] = np.array([5.0, 6.0, 5.0, 6.0])
    y[..., 1::2] = control
    difference = window_difference_batch(arms, y)
    exact = window_difference(_kept_series(arms[0], y[0]))
    assert difference.available[0]
    assert np.isfinite(difference.point[0])
    assert difference.relative_reason[0] == reason
    assert not difference.relative_bounded[0]
    assert np.isnan(difference.relative_lower[0]) and np.isnan(difference.relative_upper[0])
    _assert_relative_matches(difference, 0, _exact_relative(arms[0], y[0], exact))


@pytest.mark.slow
@pytest.mark.parameter_recovery
def test_campaign_cell_covers_near_nominal():
    record = run_cell(n_units=4, windows=48, p=0.5, rho=0.0, reps=400, seed=7)
    assert 0.90 <= record["coverage"] <= 0.99
    assert 0.90 <= record["coverage_forecast_adjusted"] <= 0.99
    shares = record["reason_shares_relative"]
    assert set(shares) == {*RELATIVE_REASONS, "kept"}
    assert sum(shares.values()) == pytest.approx(1.0)
    assert 0.90 <= record["coverage_relative"] <= 0.99


@pytest.mark.slow
@pytest.mark.parameter_recovery
def test_report_cell_shared_48_p80_reproduces_known_weak_spot():
    record = run_cell(shared=True, windows=48, p=0.8, rho=0.0, reps=2000, seed=11)
    assert (
        0.88 <= record["coverage_normal"] <= 0.93
    )  # report: .906 (normal interval); MC SE ≈ .0065
    assert record["coverage"] >= record["coverage_normal"]  # same draws; the t interval is wider
