# Adjusted replication synthesis qualification protocol

**Amended before the campaign (2026-12-05).** No qualification outcome had been generated; only the 80-replicate smoke profile had run. The n = 200 families now use fixed arms of exactly 200 units each, as v1 does; only the n = 1000 families draw realized arm sizes, `n_control ~ Binomial(2n, 1/2)`. Production withholds every interval whose observed arm has fewer than 200 units (`observed_arm_below_200`), and under the binomial law the smaller of two arms planned at 200 falls below 200 in about 96% of replicates, so the n = 200 families would have measured a regime production never serves. At n = 1000 the smaller arm stays far above 200, and unequal realized arms still exercise the coefficient's weighting. The stress panels, all at n = 200 per planned arm, likewise use fixed arms: 200 and 200, or 800 and 200 for `unequal_allocation`, as v1's 4:1 panel. Replicate counts, batches, check counts, tails and required coverage are unchanged; the unit-value volume is unchanged because every study still draws `2n` units. The first-stage coefficient is also named exactly below.

Freeze this addendum before generating qualification outcomes. It extends `replication_synthesis.md` to sets that contain a CUPED-adjusted estimate; what that protocol fixes and this addendum does not change (interval equations, known-variance reference checks, comparators) carries over, and its known-variance reference checks are reused, not rerun. The data are simulated; coverage here does not establish a guarantee for other outcome laws, study selection, sample sizes, covariate fill shares, or a particular new market.

## First stage

Each simulated experiment has per-unit `(X, Y)` with X measured before assignment. The CUPED estimate and standard error use the production equations: the inverse-n weighted within-arm coefficient $\hat\theta = \sum_a \widehat{\mathrm{Cov}}(Y_a, X_a)/n_a \big/ \sum_a \widehat{\mathrm{Var}}(X_a)/n_a$ from `ddof = 1` moments, skipping any arm whose X variance is zero (as `increment/estimation/cuped/scalar.py` does); adjusted means $\bar Y_a - \hat\theta(\bar X_a - \bar X)$; the per-arm quadratic variance on the difference scale; and the production log-scale delta method including the shared pooled $\bar X$. The log ratio is available only when both adjusted means are positive and its SE is below the native `.5` rule.

Each CUPED study also computes the production imbalance test, `covariate_balance`, a Welch t test of the arm X means at nominal `alpha = 0.001`, from its per-arm X counts, means and variances. An unadjusted study in a mixed set uses the same units with X ignored and v1's native equations, so composition never needs new draws.

Before the campaign, independent hand-enumerated `run()` results on small unit frames must match the batched equations, and the batched imbalance test must match `covariate_balance`, to relative `1e-12` on both scales: two seeds, 40 units per arm, one with unequal realized arms, one with 12 units per arm missing under `missing="zero"` and one with 12 units per arm missing under `missing="impute"`.

## Laws

- Additive scale: Gaussian `(X, Y)`, both with SD 1. Control mean 10, treatment mean `10 + theta`; X has mean 10 in both arms. Per-arm sample means come from their exact bivariate Normal law and per-arm sample covariance matrices from their exact Wishart law with `n - 1` degrees of freedom (Bartlett decomposition). This is exact for this law and mirrors v1's exact chi-square draws.
- Log-ratio scale: positive lognormal `(X, Y)` from a Gaussian copula on the logs, CV `.25`, arm means `10` and `10*exp(theta)`, X mean 10 in both arms, sampled per unit as in v1 with `log SD = sqrt(log1p(CV²))`. The copula correlation is set per arm; the realized outcome correlation is reported. The treatment effect multiplies the treatment arm's Y by `exp(theta)`.
- Precision patterns are v1's four multipliers (`balanced` 1, `precise_4x` .25, `noisy_4x` 4, `precise_10x` .1) on the first study only. They multiply the SD of both X and Y on the additive scale and the CV of both on the log-ratio scale, so each arm's correlation is unchanged.
- Typical SE is v1's design SE, `sqrt(2/n)` for an additive estimate and `.25*sqrt(2/n)` for a log ratio; `tau` and the latent effects are on that scale.
- **Covariate fill.** Per arm, `m_a ~ Binomial(n_a, .3)` units, independent of arm and outcome, have no pre-period value. Three fill settings share every draw: `s = 0` (the subgroups pooled, measuring `missing="refuse"`), `zero` (X set to 0, as `missing="zero"` does) and `impute` (X set to the pooled observed X mean of both arms, as `missing="impute"` does) at `s = .3`. On the Gaussian scale the two subgroups' sufficient statistics are drawn separately (exact Normal means and Wishart with size − 1 degrees of freedom; a subgroup of size 0 or 1 contributes zero scatter); a filled subgroup keeps its Y statistics, its X mean is the fill value and its X scatter and cross scatter are 0. On the log-ratio scale the first `m_a` units of each arm are filled.

## Grid

- Scale and arm size: `difference`/`log_ratio` × `n ∈ {200, 1000}` planned per arm, 4 families in the order (difference, 200), (difference, 1000), (log_ratio, 200), (log_ratio, 1000), indexed `f = 0..3`. The n = 200 families have exactly 200 units per arm. Each replicate of an n = 1000 family draws its realized arm sizes as `n_control ~ Binomial(2n, 1/2)` and `n_treat = 2n − n_control`.
- `K ∈ {2, 3, 5, 10, 30}`, `tau / typical SE ∈ {0, .25, 1, 3}`, v1's four precision patterns on the first study.
- Correlation and slope, 5 settings indexed `r = 0..4`: (control `ρ`, treatment `ρ`) = (0, 0), (.5, .5), (.5, .25), (.9, .9), (.9, .45). Equal correlations share one slope; `ρ/2` gives arm-specific slopes.
- Composition: number of unadjusted studies `m ∈ {0, 1, floor(K/2)}`, deduplicated, in the last `m` slots, so the precision-modified first study is always CUPED: 13 K-composition pairs.
- Components: exchangeable and prediction at every `tau`, and the common interval at `tau = 0`: 9 checks per cell. 9 × 13 × 4 patterns × 5 correlation-slope settings × 3 fill settings × 4 families = **28,080 primary checks**, each with tail `.05/28,080`.

Planned allocation is not a gating axis: only equal planned allocation is measured.

## Sampling

- 50,000 replicates per cell, in batches of 64, fixed in advance, with no rerun to pass. The last batch is partial: 16 replicates from spawn child 781. Required true coverage for a lower bound of 0.94 at tail `.05/28,080`: 0.94487 at 50,000 and 0.94495 at 48,500 replicates (0.94766 at v1's 20,000).
- Seeds: two streams per family `f` and correlation-slope setting `r`, each a NumPy `Generator(PCG64(...))`:
  - shared: `PCG64(SeedSequence([2026120201, f, r, 0]))` draws studies 2..30 once, then the latent effects of studies 1..30 and of the new setting as standard Normals. Every pattern, K (the first K − 1 shared studies), `tau` (latent effects scaled by `tau` times the typical SE), composition and fill setting reuses them.
  - first study: `PCG64(SeedSequence([2026120201, f, r, 1, pattern_index]))`, redrawn per pattern.
  - Batch `b` uses the `b`-th child of each stream (`SeedSequence.spawn`).
- Draw order per study block: arm sizes (n = 1000 families only), `m_a` (control, then treatment), unit values. Gaussian unit values are the standardized mean pairs, then the Bartlett off-diagonal Normals and chi-square factors; lognormal unit values are the copula Normals of all `2n` units, control units first.
- Volume: the lognormal families draw 3.96e10 unit values [50,000 replicates × (29 shared + 4 first-study) studies × 2 arms × (200 + 1,000) units × 2 values × 5 correlation-slope settings]. Filling adds no draws but `m_a`. The Gaussian families draw sufficient statistics only. Run one integrated job; record its runtime and the Python, NumPy and SciPy versions.

## Pass criteria

A class `(scale, component)` for sets containing a CUPED record qualifies when all four hold:

- (a) The same class qualified in v1. Additive common therefore stays withheld.
- (b) Coverage is measured on the replicates production would give an interval: those in which no CUPED study's imbalance test flags. Under these laws every CUPED study has at least two units per arm and positive X variance, so its balance is always computable.
- (c) Every one of its adjusted primary checks has an exact one-sided binomial lower bound of at least 0.94 at nominal 0.95, with tail `.05/28,080`, on that conditional count.
- (d) Unavailable or nonfinite intervals count as failures.

`refuse` qualifies a class on its `s = 0` checks; one class covers all compositions, correlations and slopes, and if any of its `s = 0` cells fails the whole class stays withheld. Each fill policy, `zero` and `impute`, joins the qualified policies only when every class that qualified also passes all of that policy's `s = .3` checks.

## Reported, not gating

- Unconditional coverage beside the conditional coverage, and the flag rate per cell.
- Mean bias for each cell, including K = 30 for each scale, n, correlation-slope setting and composition.
- Ratio of the average reported SE to the empirical SD of the CUPED first stage, and the realized outcome correlation per arm, over the shared studies at `tau = 0`.
- Widths and unavailability counts as in v1.

## Stress panels

K = 10, n = 200, `tau / typical SE = 1`, every study CUPED, recorded and never used to qualify. Arm sizes are fixed: 200 per arm, except in `unequal_allocation`. Panel `i` (in this order, from 0) uses `PCG64(SeedSequence([2026120201, 100 + i]))`, batch `b` its `b`-th spawn child, drawing `m_a`, unit values and then the latent effects.

- `unequal_allocation`: 4:1 allocation (800 control and 200 treatment units, as v1) on the additive Gaussian law with arm-specific slopes, `ρ` .9 and .45.
- `skew_additive`: skewed lognormal X and Y on the additive scale: v1's variance-one lognormal of log SD 1.5 plus 10, Gaussian copula `ρ = .5` on the logs, treatment Y shifted by `theta`.
- `effect_correlation`: `ρ` that rises with the latent effect: `ρ = .9 Φ(z)` in both arms, `z` the study's standardized latent effect, additive Gaussian law.
- `rho_09_k30`: `ρ = .9` in both arms at K = 30, n = 200, additive Gaussian law.
- `near_zero_log`: adjusted log-ratio means near zero: per-unit Normal X and Y with SD 1, X and control Y mean .1, treatment Y mean `.1*exp(theta)`, correlation .5, typical SE `sqrt(2/n)/.1`.
- `fill_08_zero` and `fill_08_impute`: fill share `s = .8` for each measured fill policy on the additive Gaussian law with `ρ = .5` in both arms.
