# Calibration protocol: per-window coin-flip switchback intervals

## Question and estimand

Do the per-window switchback intervals cover the true effect at nominal 95% when each window is assigned by its own coin flip? Two estimators are checked on the same simulated draws: the Welch t interval from the Hájek difference of arm means (`window_difference`), and the Lin interval from the forecast-adjusted fit (`window_forecast_adjusted`).

The target is the mean of τ over the kept units and their windows at unit grain, and the roster-mean τ at shared grain. The kept set varies by rep.

The percent-lift target is θ = ΣY1/ΣY0 − 1 over the kept windows of each rep, where `Y1 = y0 + τ`. Its interval is the per-window Fieller set of the Hájek difference against the weighted control mean.

## Frozen grid

- unit N ∈ {2, 4, 30} × T ∈ {48, 96, 336} × p ∈ {.5, .8} × AR(1) ρ ∈ {0, .95} (36 cells)
- shared T ∈ {48, 336} × p ∈ {.5, .8} × ρ ∈ {0, .95} (8 cells)
- extra diagnostic cell: unit N = 20, T = 14, p = .8, ρ = 0
- 2,000 reps per cell; seed for grid cell `k` (1-based, in grid order) is `k`

Cell ids: `unit-n<N>-t<T>-p<p>-rho<ρ>` and `shared-t<T>-p<p>-rho<ρ>`.

## Data-generating process

Windows are hourly, `t = 0..T−1`.

- `tod_t = 5·sin(2πt/24) + 2·cos(4πt/24)`; `dow_t = 3·sin(2πt/168)`
- per unit: level `μ_i ~ N(50, 10²)`; seasonal scale `s_i ~ Uniform(0.5, 2)`; effect offset `u_i ~ N(0, 1)`
- noise: `e_{i,0} ~ N(0,1)`, `e_{i,t} = ρ·e_{i,t−1} + √(1−ρ²)·ε`, `ε ~ N(0,1)`
- `y0 = μ_i + s_i·(tod_t + dow_t) + 2·e_{i,t}`
- effect `τ_{i,t} = 1 + u_i + 0.5·sin(2πt/24)`; `y1 = y0 + τ`
- forecast `f = μ_i + s_i·(tod_t + dow_t) + N(0,1)`, fixed before assignment
- shared grain: 10 units averaged into one roster series per window, one coin per window
- unit grain: one coin per unit-window, `P(treated) = p`
- each rep redraws outcomes, forecasts noise, and coins; population (`μ`, `s`, `u`) is drawn once per cell

Units with fewer than 2 windows in an arm are left out of that rep (Task 4). `kept_units` is the mean number of kept series over available reps. Reps with no kept unit are refusals, counted as `1 − available/reps`.

## Criterion

Report coverage against .95 and flag any cell below .93. `coverage` is the shipped Welch t interval; `coverage_normal` is the same draws with the normal quantile. `size` is the two-sided rejection rate at α = .05 of H0 (τ = 0, so `y1 = y0`) on the same draws.

## Acceptance rule (fixed before the campaign)

Every cell whose expected minority-arm window count is at least 40 must have Welch `coverage` ≥ .93. The expected count is `N·T·min(p, 1−p)` at unit grain and `T·min(p, 1−p)` at shared grain. If any such cell fails, Task 9 does not start. The coordinator either raises the warning threshold to the smallest count at which every cell passes, or takes the table to the owner.

The extra cell is diagnostic and sits outside the grid rule. Its minority count is 20 · 14 · .2 = 56, which is above 40, so the rule would otherwise apply to it. Hand value: `A = P(2 ≤ Bin(14, .8) ≤ 12) ≈ .802`, so kept units ≈ 16.0; zero-kept refusal `(1 − A)^20 ≈ 10⁻¹⁴`.

### Percent-lift rule (fixed before the campaign)

A cell is judged for the percent lift when its minority count (defined above) is at least 40 and its `bounded_share_relative` is at least .05, the share of admitted reps whose Fieller set is bounded. Every judged cell must have `coverage_relative` ≥ .93. A failing judged cell stops the run and is reported; the rule is not tuned. The verdict names the weakest judged cell (lowest `coverage_relative`) and its Monte Carlo SE, √(c(1−c)/n_bounded).

## Timing and projection (measured before the full run)

Timing probe: `unit-n30-t336-p0.5-rho0.95` took 1.93 s. The grid totals 84,480 unit-windows per rep; the timed cell has 30·336 = 10,080; so the projection is 84,480 / 10,080 ≈ 8.4 × 1.93 s ≈ 16 s. The budget is 1 hour under `agent-slots`. The projection fits, so the full campaign ran.

Measured: the full campaign (45 records) took 17.2 s wall; the summed `wall_seconds` is 16.1 s, of which 16.0 s is the 44 grid cells.

Order note: the timing probe and projection were measured before the campaign ran, as stated above. This file was written after the run and transcribes its results.

## Reproduction

```
uv run python -m calibration.switchback_windows --out /tmp/switchback-windows-<date>
```

Tests: `make test WORKERS=2 TESTS=tests/simulate/test_switchback_windows_campaign.py`. The equivalence tests pin the float estimators to the exact estimators at `rel=1e-9`, on fixed inputs and on inputs where the admission rule drops series (including a kept series with exactly two windows in an arm, which refuses the forecast-adjusted estimate only when it is the sole kept series). The report-cell test (`shared-t48-p0.8`, ρ = 0, seed 11) checks the known weak spot.

## Result (2,000 reps per cell, run 2026-12-02)

Acceptance: 34 grid cells are rule-applicable; 0 fail. The 10 grid cells below the threshold are listed as `n/a`. The extra diagnostic cell is outside the rule; its row is marked as such and is not counted.

Note, 2026-12-23: the forecast-adjusted estimator now fits one forecast slope per arm, shared by all series, instead of one per series and arm. All 45 cells were rerun with the same seeds, and the `Lin available` and `Lin coverage` columns of the unit-grain cells were replaced. Every Welch column and every shared-schedule row reproduced the 2026-12-02 values. The campaign took 12.6 s of summed `wall_seconds`. The frozen grid, data-generating process and acceptance rule are unchanged. Forecasts here are linearly related to the outcome, so this grid does not exercise the bias that a slope per series has under a curved relation: the earlier estimator covered .9356 to .9615 in the unit-grain grid cells.

| cell | minority count | kept units | Welch coverage | normal coverage | size | mean width | Lin available | Lin coverage | acceptance |
|---|---|---|---|---|---|---|---|---|---|
| unit-n2-t48-p0.5-rho0 | 48 | 2 | 0.9495 | 0.9455 | 0.051 | 4.76 | 2000 | 0.959 | pass |
| unit-n2-t48-p0.5-rho0.95 | 48 | 2 | 0.955 | 0.949 | 0.045 | 4.179 | 2000 | 0.9585 | pass |
| unit-n2-t48-p0.8-rho0 | 19.2 | 2 | 0.937 | 0.921 | 0.064 | 6.672 | 2000 | 0.9435 | n/a |
| unit-n2-t48-p0.8-rho0.95 | 19.2 | 2 | 0.9395 | 0.926 | 0.061 | 6.276 | 2000 | 0.946 | n/a |
| unit-n2-t96-p0.5-rho0 | 96 | 2 | 0.9515 | 0.95 | 0.048 | 2.929 | 2000 | 0.953 | pass |
| unit-n2-t96-p0.5-rho0.95 | 96 | 2 | 0.95 | 0.948 | 0.05 | 2.735 | 2000 | 0.955 | pass |
| unit-n2-t96-p0.8-rho0 | 38.4 | 2 | 0.954 | 0.9495 | 0.0455 | 4.284 | 2000 | 0.949 | n/a |
| unit-n2-t96-p0.8-rho0.95 | 38.4 | 2 | 0.9375 | 0.93 | 0.063 | 4.351 | 2000 | 0.9505 | n/a |
| unit-n2-t336-p0.5-rho0 | 336 | 2 | 0.9405 | 0.9405 | 0.0595 | 2.172 | 2000 | 0.95 | pass |
| unit-n2-t336-p0.5-rho0.95 | 336 | 2 | 0.9465 | 0.946 | 0.0535 | 1.898 | 2000 | 0.9435 | pass |
| unit-n2-t336-p0.8-rho0 | 134.4 | 2 | 0.9455 | 0.945 | 0.0545 | 1.953 | 2000 | 0.9585 | pass |
| unit-n2-t336-p0.8-rho0.95 | 134.4 | 2 | 0.9585 | 0.9585 | 0.04 | 1.499 | 2000 | 0.9475 | pass |
| unit-n4-t48-p0.5-rho0 | 96 | 4 | 0.9425 | 0.9405 | 0.0565 | 2.963 | 2000 | 0.9445 | pass |
| unit-n4-t48-p0.5-rho0.95 | 96 | 4 | 0.943 | 0.9415 | 0.0565 | 3.339 | 2000 | 0.954 | pass |
| unit-n4-t48-p0.8-rho0 | 38.4 | 4 | 0.9475 | 0.9375 | 0.053 | 4.45 | 2000 | 0.961 | n/a |
| unit-n4-t48-p0.8-rho0.95 | 38.4 | 4 | 0.95 | 0.943 | 0.05 | 4.351 | 2000 | 0.9425 | n/a |
| unit-n4-t96-p0.5-rho0 | 192 | 4 | 0.9425 | 0.9425 | 0.058 | 2.096 | 2000 | 0.9555 | pass |
| unit-n4-t96-p0.5-rho0.95 | 192 | 4 | 0.9495 | 0.9495 | 0.0505 | 2.702 | 2000 | 0.9515 | pass |
| unit-n4-t96-p0.8-rho0 | 76.8 | 4 | 0.95 | 0.9435 | 0.051 | 3.16 | 2000 | 0.955 | pass |
| unit-n4-t96-p0.8-rho0.95 | 76.8 | 4 | 0.9435 | 0.9395 | 0.0565 | 2.744 | 2000 | 0.9525 | pass |
| unit-n4-t336-p0.5-rho0 | 672 | 4 | 0.9545 | 0.9545 | 0.044 | 1.397 | 2000 | 0.9505 | pass |
| unit-n4-t336-p0.5-rho0.95 | 672 | 4 | 0.9525 | 0.9525 | 0.048 | 1.673 | 2000 | 0.9555 | pass |
| unit-n4-t336-p0.8-rho0 | 268.8 | 4 | 0.9545 | 0.9535 | 0.0465 | 1.628 | 2000 | 0.9475 | pass |
| unit-n4-t336-p0.8-rho0.95 | 268.8 | 4 | 0.956 | 0.9545 | 0.0445 | 1.688 | 2000 | 0.949 | pass |
| unit-n30-t48-p0.5-rho0 | 720 | 30 | 0.9445 | 0.9445 | 0.0545 | 1.08 | 2000 | 0.94 | pass |
| unit-n30-t48-p0.5-rho0.95 | 720 | 30 | 0.9415 | 0.941 | 0.0585 | 1.083 | 2000 | 0.9535 | pass |
| unit-n30-t48-p0.8-rho0 | 288 | 29.99 | 0.946 | 0.944 | 0.055 | 1.417 | 2000 | 0.9505 | pass |
| unit-n30-t48-p0.8-rho0.95 | 288 | 29.99 | 0.9535 | 0.951 | 0.0475 | 1.543 | 2000 | 0.9545 | pass |
| unit-n30-t96-p0.5-rho0 | 1440 | 30 | 0.953 | 0.9525 | 0.0475 | 0.891 | 2000 | 0.95 | pass |
| unit-n30-t96-p0.5-rho0.95 | 1440 | 30 | 0.957 | 0.957 | 0.044 | 0.822 | 2000 | 0.954 | pass |
| unit-n30-t96-p0.8-rho0 | 576 | 30 | 0.951 | 0.951 | 0.0485 | 1.081 | 2000 | 0.954 | pass |
| unit-n30-t96-p0.8-rho0.95 | 576 | 30 | 0.946 | 0.9445 | 0.055 | 1.145 | 2000 | 0.95 | pass |
| unit-n30-t336-p0.5-rho0 | 5040 | 30 | 0.9495 | 0.9495 | 0.051 | 0.501 | 2000 | 0.942 | pass |
| unit-n30-t336-p0.5-rho0.95 | 5040 | 30 | 0.947 | 0.947 | 0.051 | 0.461 | 2000 | 0.9465 | pass |
| unit-n30-t336-p0.8-rho0 | 2016 | 30 | 0.9475 | 0.9475 | 0.0525 | 0.569 | 2000 | 0.943 | pass |
| unit-n30-t336-p0.8-rho0.95 | 2016 | 30 | 0.9445 | 0.9445 | 0.0555 | 0.582 | 2000 | 0.947 | pass |
| shared-t48-p0.5-rho0 | 24 | 1 | 0.9545 | 0.9485 | 0.0445 | 5.062 | 2000 | 0.9525 | n/a |
| shared-t48-p0.5-rho0.95 | 24 | 1 | 0.952 | 0.945 | 0.0485 | 5.766 | 2000 | 0.9585 | n/a |
| shared-t48-p0.8-rho0 | 9.6 | 1 | 0.9269 | 0.9109 | 0.0741 | 7.52 | 1996 | 0.9319 | n/a |
| shared-t48-p0.8-rho0.95 | 9.6 | 1 | 0.9375 | 0.923 | 0.063 | 6.069 | 1993 | 0.9242 | n/a |
| shared-t336-p0.5-rho0 | 168 | 1 | 0.946 | 0.9445 | 0.054 | 2.66 | 2000 | 0.952 | pass |
| shared-t336-p0.5-rho0.95 | 168 | 1 | 0.9585 | 0.9575 | 0.042 | 2.566 | 2000 | 0.9515 | pass |
| shared-t336-p0.8-rho0 | 67.2 | 1 | 0.9525 | 0.95 | 0.048 | 3.177 | 2000 | 0.959 | pass |
| shared-t336-p0.8-rho0.95 | 67.2 | 1 | 0.952 | 0.9485 | 0.048 | 3.499 | 2000 | 0.952 | pass |
| unit-n20-t14-p0.8-rho0 (extra, diagnostic) | 56 | 16.03 | 0.9575 | 0.9425 | 0.044 | 1.614 | 2000 | 0.958 | diagnostic, outside rule |

## Findings for Task 9

- Every rule-applicable grid cell (34) has Welch coverage between .9405 and .9585. The lowest is unit N = 2, T = 336, p = .5, ρ = 0.
- Shared T = 48, p = .8 is the known weak spot. Its minority count is 9.6, so the rule does not apply. Normal-quantile coverage is .911 (ρ = 0) and .923 (ρ = .95), against the report's .906. The t interval gives Welch coverage .9269 (ρ = 0) and .9375 (ρ = .95); its Welch size is .0741 at ρ = 0. Lin coverage is .9319 (ρ = 0) and .9242 (ρ = .95). The guide must carry this cell as a documented under-coverage.
- Unit N = 2 and N = 4 at T = 48, p = .8 have minority counts of 19.2 and 38.4 and Welch coverage of .937 to .950. They are below the rule's threshold, so they are reported but not gated.
- Welch is available in every rep of every cell except shared T = 48, p = .8, where 1,998 (ρ = 0) and 1,999 (ρ = .95) of 2,000 reps are available.
- Lin (rerun 2026-12-23) is available in every rep of every unit-grain cell, with coverage from .94 (N = 30, T = 48, p = .5, ρ = 0) to .961 (N = 4, T = 48, p = .8, ρ = 0) in the 36 grid cells. It is available in fewer than 2,000 reps only at shared T = 48, p = .8 (1,996 at ρ = 0 and 1,993 at ρ = .95), where the single series has fewer than three windows in one arm.
- The extra diagnostic cell refused 0 of 2,000 reps under Welch (the hand value was ≈10⁻¹⁴) and 0 under Lin, whose coverage is .958. The cell is outside the acceptance rule.

## Percent-lift result (2,000 reps per cell, run 2026-12-03)

Per-cell percent-lift results for all 45 records are in `switchback_windows_percent_lift.md`, linked here. The additive columns above reproduce exactly in that run.

Verdict: PASS. All 34 rule-applicable cells have `coverage_relative` ≥ .93. The weakest judged cell is unit N = 2, T = 336, p = .5, ρ = 0, at .9405 with Monte Carlo SE .0053 (n_bounded = 2,000), 2.0 SE above .93. Shared T = 48, p = .8, ρ = 0 is at .9269, below .93; it is outside the rule (minority 9.6), so it is the under-coverage reported above and is not gated.
