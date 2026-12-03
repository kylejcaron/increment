"""Float calibration estimators pinned to the exact per-window estimators, and cell coverage."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from calibration.switchback_windows import (
    draw,
    population,
    run_cell,
    window_difference_batch,
    window_forecast_adjusted_batch,
)
from increment.estimation.switchback_windows import (
    series_moments,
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
        exact = window_difference(
            tuple(
                series_moments(tuple(bool(v) for v in a), tuple(Fraction(float(v)) for v in row))
                for a, row in zip(arms[r], y[r], strict=True)
            )
        )
        exact_adjusted = window_forecast_adjusted(
            tuple(tuple(bool(v) for v in a) for a in arms[r]),
            _fractions(y[r]),
            _fractions(f[r]),
        )
        assert exact.center is not None and exact_adjusted.center is not None
        assert (difference.point[r], difference.se[r], difference.dof[r]) == pytest.approx(
            (float(exact.center), exact.se, exact.dof), rel=1e-9
        )
        assert (adjusted.point[r], adjusted.se[r], adjusted.dof[r]) == pytest.approx(
            (float(exact_adjusted.center), exact_adjusted.se, exact_adjusted.dof), rel=1e-9
        )


def _exact_on_kept(arms, y, f):
    """Exact estimators on the series Task 4 keeps (at least two windows per arm)."""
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


def test_float_estimators_match_exact_estimators_with_dropped_units():
    arms = np.zeros((2, 3, 8), dtype=bool)
    arms[0, 0, 0] = True  # unit 0: one treated window, dropped
    arms[0, 1, :3] = True  # unit 1: three treated, kept
    arms[0, 2, ::2] = True  # unit 2: four treated, kept
    arms[1, 0, 0] = True  # unit 0: dropped again
    arms[1, 1, :2] = True  # unit 1: exactly two treated, kept, but the forecast fit is refused
    arms[1, 2, ::2] = True  # unit 2: kept
    rng = np.random.default_rng(5)
    y = rng.normal(50.0, 2.0, size=arms.shape)
    f = rng.normal(50.0, 2.0, size=arms.shape)
    difference = window_difference_batch(arms, y)
    adjusted = window_forecast_adjusted_batch(arms, y, f)
    for r in range(2):
        exact_difference, _ = _exact_on_kept(arms[r], y[r], f[r])
        assert exact_difference.center is not None
        assert (difference.point[r], difference.se[r], difference.dof[r]) == pytest.approx(
            (float(exact_difference.center), exact_difference.se, exact_difference.dof), rel=1e-9
        )
    _, exact_adjusted = _exact_on_kept(arms[0], y[0], f[0])
    assert exact_adjusted.center is not None
    assert (adjusted.point[0], adjusted.se[0], adjusted.dof[0]) == pytest.approx(
        (float(exact_adjusted.center), exact_adjusted.se, exact_adjusted.dof), rel=1e-9
    )
    _, refused = _exact_on_kept(arms[1], y[1], f[1])
    assert refused.center is None
    assert not np.isfinite(adjusted.point[1])


def test_campaign_cell_covers_near_nominal():
    record = run_cell(n_units=4, windows=48, p=0.5, rho=0.0, reps=400, seed=7)
    assert 0.90 <= record["coverage"] <= 0.99
    assert 0.90 <= record["coverage_forecast_adjusted"] <= 0.99


@pytest.mark.slow
@pytest.mark.parameter_recovery
def test_report_cell_shared_48_p80_reproduces_known_weak_spot():
    record = run_cell(shared=True, windows=48, p=0.8, rho=0.0, reps=2000, seed=11)
    assert (
        0.88 <= record["coverage_normal"] <= 0.93
    )  # report: .906 (normal interval); MC SE ≈ .0065
    assert record["coverage"] >= record["coverage_normal"]  # same draws; the t interval is wider
