# Learned relative-lift prior qualification protocol

This campaign freezes independent reference answers and performance workloads for a relative-lift posterior that
combines a prior learned from past experiments with one new experiment's measurement. It qualifies numerical accuracy
and latency at the listed inputs only. It does not validate that a history is comparable, that past estimates are
unbiased, or that a learned prior predicts later experiments.

## Model

All effects are fractional treatment/control lifts. With prior scale `a`, the population center has prior
`mu ~ Normal(0, a^2)` and the population spread `tau ~ HalfNormal(a)`. Each past experiment `i` has a true effect `r_i`
and an estimate `y_i ~ Normal(r_i, se_i^2)`. The new experiment has true effect `r` and one measurement
`x ~ Normal(r, s^2)`, which enters the posterior exactly once.

- **Normal effects:** `r_i, r | mu, tau ~ Normal(mu, tau^2)`.
- **Student-t effects:** `r_i, r | mu, tau ~ t_4(location = mu, scale = tau)`, independently for every experiment.

Every query concerns the posterior of the new experiment's true effect `r`, on the linear fractional scale.

## Fixtures

Histories (estimate, standard error), with prior scale:

| History | Prior scale | Past experiments |
|---|---|---|
| `baseline` | 0.12 | (-0.03, 0.018), (0.04, 0.035), (0.105, 0.08) |
| `strong` | 1.0 | (-0.45, 0.30), (0.33, 0.35), (1.70, 0.40) |
| `outlier` | 0.12 | (0.01, 0.02), (0.02, 0.025), (0.015, 0.03), (0.40, 0.03) |
| `near_zero_spread` | 0.12 | (0.03, 0.01), (0.031, 0.012), (0.029, 0.011), (0.030, 0.010) |
| `symmetric` | 0.12 | (-0.05, 0.02), (0.05, 0.02) |

Targets (measurement, standard error, threshold):

| Fixture | History | Target | Threshold | Purpose |
|---|---|---|---|---|
| `narrow` | `baseline` | (0.07, 0.025) | 0.025 | Planning example |
| `second` | `baseline` | (-0.12, 0.035) | 0.025 | Second timing target |
| `surprising` | `baseline` | (1.92, 0.025) | 0.025 | Sixteen prior scales from the center, narrow SE |
| `noisy` | `baseline` | (0.07, 1.2) | 0.025 | SE large relative to the historical spread |
| `strong` | `strong` | (0.65, 0.37) | 0.25 | Existing Student-t standalone example |
| `outlier` | `outlier` | (0.02, 0.03) | 0.025 | One past experiment far from the others |
| `near_zero_spread` | `near_zero_spread` | (0.03, 0.01) | 0.025 | Spread near zero |
| `symmetric` | `symmetric` | (0.0, 0.03) | 0.0 | Exact symmetry: P(r > 0) = 0.5, equal expected parts |

Queries, for each family and fixture: `cdf(0)`, `survival(0)`, `survival(threshold)`,
`probability_between(-0.01, 0.01)`, `probability_between(m, m + 1e-6)` where `m` is the reference median rounded to
twelve significant digits, `cdf(t_lo)` and `survival(t_hi)` at points whose reference tail mass lies between `1e-12`
and `1e-8` (frozen in the report), `expected_positive_part`, `expected_negative_part`, `quantile` at 0.01, 0.05, 0.5 and
0.95, and `isf(0.01)`. Points that depend on reference values are rounded and frozen before any production comparison.

## Reference construction

References never call production estimators, quadrature or posterior code.

- **Normal effects:** for each spread `tau`, the past estimates, the measurement and `r` are jointly Normal. The
  marginal likelihood and the conditional mean and SD of `r` come from a dense Cholesky factorization of the covariance
  in ball arithmetic (python-flint) at 200 bits, repeated at 300 bits. Queries integrate the conditional Normal answers
  over `log tau` with composite Gauss-Legendre panels.
- **Student-t effects:** the t_4 density is written as a Normal scale mixture, `t_4(u) = E[N(u; 0, 1/lambda)]` with
  `lambda ~ Gamma(shape 2, rate 2)`, independently for every experiment. Each past experiment's likelihood given
  `(mu, tau)` integrates its precision over uniform composite Gauss-Legendre panels in `log lambda`. Given
  `(mu, tau, lambda)` the new experiment's true effect is Normal, so masses between query thresholds and their first
  moments are closed-form Normal pieces, computed in the tail that avoids cancellation. The outer integral uses composite
  Gauss-Legendre panels over `log tau` and `mu`; location panels break at every query threshold and at offsets of
  `tau / 16` to `16 tau` around it, because at small spread `P(r > t | mu)` changes over a width of order `tau`. This
  path runs in double precision with compensated summation. Exact ball-arithmetic precision for it costs about a day of
  machine time and is not used.
- **Independence checks for Student-t:** at 64 sampled `(mu, tau)` points, a past experiment's likelihood and a target
  interval mass from the mixture rule are compared with direct integration of the latent effect against the t_4
  density by flint's rigorous interval integrator at 200 bits; they must agree within `1e-12` relative. Double-precision
  rounding of the whole pipeline is checked by running it with Normal effects (one precision node) against the exact
  Cholesky reference.

Quantiles start from a cubic interpolation of a lattice of cumulative probabilities. One Newton step is taken and its
result is evaluated in a further sweep in both configurations; the stored value applies one more Newton correction from
that point. Its uncertainty is the quadratic-convergence bound on that correction plus the probability uncertainty at
the evaluated point divided by the density there.

Each reference is computed with two independent configurations (different panel widths, quadrature orders and
truncation points). The reported error bound for each query is the configuration difference (and, for Normal effects,
the precision difference) plus analytic bounds on omitted mass: location beyond the outer range, spread below or above
its range, precision below or above its range, and pruned mixture components. A fixture is blessed only if that bound is
at most one tenth of the query's budget below.

Self-checks: the double-precision outer machinery run with Normal effects must match the Cholesky reference within
`1e-11`; the `symmetric` fixture must give probability 0.5 and equal expected parts within `1e-11`; and substituting the
other family, or counting the measurement twice, must change the planning fixture's answer by more than one hundred
times its budget, so the comparison detects both mistakes.

## Budgets

- Probabilities and interval masses: absolute `1e-10`; for a positive mass `p <= 1e-4`, `min(1e-10, 1e-6 * p)`.
- Expected positive and negative parts: `1e-10 + 1e-6 * |value|`.
- Quantiles: effect error at most `1e-9 + 1e-6 * |q|`, **and** a tail residual, including numerical error, at most
  `min(1e-10, 1e-6 * alpha)` for the requested tail `alpha`; the only exception is the existing adjacent-float bracket.
  Every returned quantile also needs a value bracket: two evaluated effects within that effect tolerance whose tail
  estimates, including error allowances, straddle the requested probability.
- Reference uncertainty counts against the budget. A required finite answer may not pass by being reported
  unavailable. Before tuning, the production comparison designates at least one query per family that a correct
  implementation cannot resolve within budget, and asserts its specific unavailable reason while every other query on
  the same posterior stays available.

## Performance workload

For each family and `n` in {3, 30, 150}: unique past experiments `i = 0..n-1` with estimate
`0.04 * sin(i + 1) + 0.0001 * i`, standard error `0.02 + 0.003 * (i mod 7)` and prior scale 0.12. Two independently
configured targets with fractional likelihoods (0.07, 0.025) and (-0.12, 0.035). For a frame fixture, each arm has
200 units; arm means are 10 and `10 * (1 + x)`; units alternate `+d, -d` about the arm mean with
`d = 10 * s * sqrt(199 / (1 + (1 + x)^2))`. The resulting likelihood pair is checked before timing.

Per target: median, the 90% interval, `cdf(0)`, `survival(0)`, `quantile(0.01)`, `isf(0.01)`,
`probability_between(-0.01, 0.01)` and both expected parts.

Engineering budgets, measured on one Apple M3 Pro arm64 core with locked dependencies, one numerical-library thread,
recorded environment and peak memory. One warmup, then three repetitions; the median seconds for the whole batch of
two targets counts.

| Family | Cold, 3 / 30 / 150 experiments | Warm, 3 / 30 / 150 experiments |
|---|---|---|
| Normal | 5 / 10 / 25 s | 2 / 3 / 5 s |
| Student-t | 20 / 40 / 120 s | 2 / 3 / 5 s |

Cold runs use fresh processes and start timing after imports; they exclude fixture generation, process startup and
history selection, but include building the report's posterior. Warm runs repeat the queries on the same live rows.
Standalone timings on the same inputs are recorded for comparison. A miss means optimizing and remeasuring both accuracy
and latency; thresholds, the probability law and the two-family scope do not change.

## Outputs

`python -m calibration.learned_relative_priors check` writes `calibration/reports/learned_relative_priors_v1.json` with
inputs, precision, methods, configurations, every reference value and its error bound, self-check outcomes, protocol
and script hashes and library versions. Two further commands use that report: `compare --family normal|student_t`
compares the production posterior with it, and `benchmark --scope private|live` runs the performance workload against
the private posterior or through `run`. They are added with the code they measure. Each command prints one pass or fail
line per family and size or fixture and exits nonzero on any failure.
