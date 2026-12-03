# Switchback percent-lift calibration protocol

Calibrates the Fieller percent-lift bounds for switchback replicate laws. The
shipped estimator is `increment.estimation.contrast`; `calibration/switchback_percent_lift.py`
reproduces its bounds on vectorized replicates. The equivalence test
`tests/simulate/test_switchback_percent_lift_campaign.py` pins the two together.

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
  `joint_covariance_unrepresentable`, `joint_covariance_indefinite`,
  `zero_relative_variance`, `relative_unrepresentable` (finite-set failure). Empty string otherwise.
- Degenerate-covariance tests (`joint_covariance_indefinite`, `joint_covariance_unrepresentable`, `zero_relative_variance`) use exact rational arithmetic on the same float moments the shipped estimator reads, whenever the determinant lies within 1e-9 of its terms.
- Published bounds only where the reason is empty and `c > 0` with `A = c² − q²var_c > 0`.
- A cell is judged when it is eligible: order probability 0.5 or a fixed-count schedule, and a continuous outcome or a conversion with base rate at least 0.3; and at least 5% of its admitted draws are bounded. Cells at order probability 0.8 and conversions with base rate 0.05 are measured and published, not judged.
- A cell passes when judged, relative coverage among published bounds ≥ 0.93, and the additive and relative tests at zero never disagree on the same replicate (disagreement = 0). The relative test rejects zero exactly when zero lies outside the Fieller set.

Admission: unit paired laws use `unit_cycle_admission_rule` on the total CT count, inclusive;
shared paired laws add `0 < CT < n·cycles`; fixed laws require every period treated and
untreated in the replicate.

## Record fields

Each cell writes one JSON record (`<cell.id>.json`): cell parameters, `admitted`, `bounded_share`,
`unbounded_set_share`, `coverage_relative`, `coverage_relative_all`, `coverage_additive`,
`median_width`, `disagreement`, `reason_shares` (every reason plus `kept`), `eligible`,
`judged`, `passes`, `wall_seconds`, `seed`, `reps`.

## Timing

`uv run --no-sync python -m calibration.switchback_percent_lift --time-one` times the first
grid cell and prints the seconds and cell count. Measured on this machine:
`independent-continuous-n4-cv0.1-null` took 0.028 s (grid of 400 cells).

## Running

The full campaign is a later task and is not run by this protocol revision. Results go to a
new directory passed with `--out`; files are created exclusively and never overwritten.

## Results

Pending the full campaign run.
