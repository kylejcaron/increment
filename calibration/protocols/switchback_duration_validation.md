# Planner power for switchbacks longer than the pilot

The switchback planner sizes a test longer than its pilot by drawing each extra cycle, whole and
with replacement, from the same unit's pilot cycles. This check asks whether that gives the right
power.

## Setup

- **Data model:** the several-arm calibration's (`switchback_multiple_arms.md`): control and three
  arms with one position each, a normal level per unit (mean 100, SD 15), and AR(1) period noise
  (SD 10, autocorrelation ρ) that carries over cycle boundaries.
- **Pilot:** one draw of 200 units × 14 cycles with no effect. A large pilot keeps its own sampling
  error small, so the check isolates the resampling.
- **Planned design:** 40 units at 28 and 56 cycles, two-sided at 0.05 / 3 per arm, 4,096 simulated
  experiments, at three effects chosen for a true power near 0.45, 0.65 and 0.85.
- **Truth:** 4,096 new experiments of the same length from the data model.
- **Pass rule, set before the run:** planner and true power differ by at most 0.05 wherever the true
  power is between 0.3 and 0.95.

## Results

Run on 2026-12-21. All 36 comparisons were judged and passed.

| ρ | Cycles | Comparisons | Largest difference in power |
|---:|---:|---:|---:|
| 0 | 28 | 9 | 0.023 |
| 0 | 56 | 9 | 0.021 |
| 0.5 | 28 | 9 | 0.017 |
| 0.5 | 56 | 9 | 0.027 |

The planner was slightly high on average: by 0.011 at ρ = 0 and 0.006 at ρ = 0.5. The Monte Carlo
standard error of one difference is about 0.011. The records are in
`switchback_duration_validation.rho0.json` and `switchback_duration_validation.rho0.5.json`.

## What is not covered

Trends, weekly patterns and shocks lasting several cycles. The planner treats a unit's cycles as
interchangeable, so a pilot should span those patterns.

## Reproduction

    uv run python -m calibration.switchback_duration_validation --out <file> --rho 0
    uv run python -m calibration.switchback_duration_validation --out <file> --rho 0.5
