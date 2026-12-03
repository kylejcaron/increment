# Switchback percent-lift calibration protocol

Calibrates the Fieller percent-lift bounds for switchback replicate laws. The
shipped estimator is `increment.estimation.contrast`; `calibration/switchback_percent_lift.py`
reproduces its bounds on vectorized replicates. The equivalence test
`tests/simulate/test_switchback_percent_lift_campaign.py` pins the two together.

## Estimand

Target: θ = ΣY1/ΣY0 − 1 over the replicate's population, the relative lift the Fieller set bounds.
Additive target: δ = mean of (Y1 − Y0) over units, cycles and periods (the mean that `D_i` estimates).

## Grid

400 cells, generated in deterministic order by `cells()`. Seeds are
`20261201 + index`, pinned in the grid.

- Continuous outcome: 5 laws × n ∈ {4, 6, 10, 30} × cv ∈ {0.1, 0.6, 1.0} × effect ∈ {null, mult, add, het}
  = 240 cells, 20,000 replicates each.
- Conversion outcome: 5 laws × n ∈ {4, 6, 10, 30} × base ∈ {0.05, 0.3} × cv ∈ {0.1, 0.6} × θ ∈ {0, 0.2}
  = 160 cells, 10,000 replicates each.

Laws: `independent` (paired CT, p=0.5, unit-cycle), `independent_p8` (p=0.8),
`shared` (paired, p=0.5, shared-block), `fixed_count_unit` (K=4, m=1),
`fixed_count_shared` (K=4, m=2).

## Data-generating process

- Unit level: lognormal with mean 1 and cv; shared laws use an AR(1) block level (ρ=0.8).
- Continuous: `Y0 = 100·level·τ·exp(0.3·ε − 0.045)`, `ε` AR(1) with ρ=0.7 along cycles×periods.
  Effects: null `Y1=Y0`; mult `Y1=1.1·Y0`; add `Y1=Y0+10`; het `Y1=Y0·(1+θ)`, `θ~N(0.1, 0.15)`.
- Conversion: `q0 = clip(base·level·τ, 0, 0.95)`, `q1 = clip(q0·(1+θ), 0, 1)`. Shared laws
  average ten roster draws per block; unit laws use one Bernoulli per unit-cycle-period over 8 cycles (continuous laws use 2 cycles).
- Paired assignment: CT indicator with probability p, inverse-probability weights.
  Fixed-count assignment: m treated periods of K per cycle, by rank of random keys.

## Estimator and acceptance rule

For each replicate, with `n` units (or blocks) and `dof = n−1`:

- `q = t_{α/2, dof}`, `α = 0.05`. Fieller set `{θ : (a − θc)² ≤ q²(var_a − 2θ·cov + θ²·var_c)}`.
- Reasons, in precedence order: `zero_denominator`, `nonpositive_arm_mean`,
  `relative_unrepresentable` (non-finite point), `zero_standard_error`, `zero_variance`,
  `joint_covariance_indefinite`, `zero_relative_variance`, `joint_covariance_unrepresentable`,
  `relative_unrepresentable` (finite-set failure). Empty string otherwise.
- Degenerate-covariance tests (`joint_covariance_indefinite`, `zero_relative_variance`) use exact rational arithmetic on the same float moments the shipped estimator reads, whenever the determinant lies within 1e-9 of its terms.
- Published bounds only where the reason is empty and `c > 0` with `A = c² − q²var_c > 0`.
- A cell is judged when it is eligible: order probability 0.5 or a fixed-count schedule, and a continuous outcome or a conversion with base rate at least 0.3; and at least 5% of its admitted, non-dropped draws are bounded (`bounded_share`). Cells at order probability 0.8 and conversions with base rate 0.05 are measured and published, not judged.
- A cell passes when judged, relative coverage among published bounds ≥ 0.93, and the additive and relative tests at zero never disagree on the same replicate (disagreement = 0). The relative test rejects zero exactly when zero lies outside the Fieller set.

If a judged cell fails, the method goes back to the owner, and Tasks 9–10 wait.

Admission: unit paired laws use `unit_cycle_admission_rule` on the total CT count, inclusive;
shared paired laws add `0 < CT < n·cycles`; fixed laws require every period treated and
untreated in the replicate.

## Record fields

Each cell writes one JSON record (`<cell.id>.json`): cell parameters, `admitted` (assignment-law share
of all replicates), `dropped_no_events` (share of all replicates that are admitted but have no control-arm event), `bounded_share`
(share of admitted, non-dropped replicates with a published bound), `unbounded_set_share`,
`coverage_relative`, `coverage_relative_all`, `coverage_additive`, `median_width`, `disagreement`,
`reason_shares` (every reason plus `kept`, over analysed replicates), `eligible`, `judged`, `passes`,
`wall_seconds`, `seed`, `reps`.

## Timing

Measured on this machine for the full run on the final code: 41.2 s wall for all 400 cells
(40.3 s summed over cell times). Projected total from the slowest cell class: conversion with
`fixed_count_unit` averages 0.284 s per cell, so 400 × 0.284 s ≈ 114 s (an upper bound; the
measured total is 41.2 s). `--time-one` times a single cell and is not the projection basis.

## Running

Run on the final code:
`uv run --no-sync python -m calibration.switchback_percent_lift --out calibration/results/switchback_percent_lift`.
Results go to a new directory passed with `--out`; files are created exclusively and never overwritten.
The results directory is not tracked in git and is referenced by this path.

## Results

Verdict: ACCEPTED. 256 judged cells, all 256 pass. Minimum relative coverage among judged cells is
0.946 (target 0.93). Additive and relative tests disagree on 0 replicates across all cells. No judged
cell failed, so the escalation rule did not trigger.

Per law and outcome (coverage over judged cells only; bounded and unbounded-set shares are medians over all cells in the group; zero_variance and dropped_no_events are maxima):

| outcome | law | cells | judged | passed | min coverage (judged) | median bounded | median unbounded set | max zero_variance | max dropped_no_events |
|---|---|---|---|---|---|---|---|---|---|
| continuous | independent | 48 | 48 | 48 | 0.950 | 0.997 | 0.003 | 0.0000 | 0.000 |
| continuous | independent_p8 | 48 | 0 | 0 | n/a | 0.924 | 0.076 | 0.0000 | 0.000 |
| continuous | shared | 48 | 48 | 48 | 0.950 | 0.998 | 0.002 | 0.0000 | 0.000 |
| continuous | fixed_count_unit | 48 | 48 | 48 | 0.949 | 0.999 | 0.001 | 0.0000 | 0.000 |
| continuous | fixed_count_shared | 48 | 48 | 48 | 0.949 | 0.999 | 0.001 | 0.0000 | 0.000 |
| conversion | independent | 32 | 16 | 16 | 0.946 | 0.504 | 0.422 | 0.0049 | 0.159 |
| conversion | independent_p8 | 32 | 0 | 0 | n/a | 0.363 | 0.519 | 0.0012 | 0.163 |
| conversion | shared | 32 | 16 | 16 | 0.951 | 0.851 | 0.137 | 0.0113 | 0.065 |
| conversion | fixed_count_unit | 32 | 16 | 16 | 0.947 | 0.795 | 0.203 | 0.0025 | 0.034 |
| conversion | fixed_count_shared | 32 | 16 | 16 | 0.949 | 0.939 | 0.058 | 0.0087 | 0.012 |

Additive coverage over all cells: minimum 0.935, median 0.963. The 144 unjudged cells are all
ineligible (order probability 0.8 or conversion base 0.05); no eligible cell fell below the 5% bounded floor.
Per-cell unbounded-set and zero-variance shares are in the records; the table gives their medians and maxima as labelled.
Full records: `calibration/results/switchback_percent_lift/` (400 JSON files).
