# Replication synthesis: confirming campaign for large study counts

Commit this protocol before generating any coverage outcome. It decides whether the
unadjusted difference-scale exchangeable mean and prediction intervals keep a study-count
limit. The data are simulated; coverage here does not establish a guarantee for other
outcome laws, study selection, arm sizes, or a particular new market.

## Classes

Checked (pass/fail), each with production's formulas on unadjusted difference estimates:

- `exchangeable`: the equal-experiment mean, its `t_(K-1)` interval at .95 with the
  sampling-variance floor `sqrt(sum(se^2)) / K` (`fit_mean(model="exchangeable")`).
- `prediction`: the Q-profile prediction of a new true effect with lower chi-square tail
  `.025` and outer one-sided Normal tail `.0125` (`predict_new_effect`).

Descriptive (recorded, never pass/fail, never used to widen or narrow a class):

- Log-ratio common effect (`fit_mean(model="common")` on log mean ratios with production's
  delta-method SE and its `se < .5` rule) at lognormal CV 3, control 500 / treatment 4,500
  units, K = 30, tau = 0. Coverage is recorded against the true effect zero and against the
  pool's mean log ratio; the log-ratio exchangeable mean is recorded beside it against the
  pool mean.
- Difference prediction under non-Normal setting effects of mean zero and SD tau, for
  every family, every K and tau ratio .25, 1 and 3: skewed (shifted lognormal of log SD 1,
  `(exp(Z) - e^(1/2)) / sqrt((e - 1) e)`) and heavy-tailed (Student t with 3 df divided by
  `sqrt(3)`). The K setting effects and the new one are drawn from the same law.

## Pools

One pool of P = 100,000 studies per outcome family, 100 times the largest K, simulated at
the unit level with true effect zero (both arms draw from the same law). Each study is one
of four cells, mixed within the pool by fixed counts (control/treatment units):

| Cell | Control | Treatment | Share | Studies |
|---|---|---|---|---|
| 1:1 small | 200 | 200 | 30% | 30,000 |
| 1:1 large | 2,000 | 2,000 | 20% | 20,000 |
| 1:9 small | 200 | 1,800 | 30% | 30,000 |
| 1:9 large | 2,000 | 18,000 | 20% | 20,000 |

The smaller arm has at least 200 units, as production requires. Families (unit outcome
laws, arm mean 10 unless stated):

1. `normal`: Normal, SD 1.
2. `lognormal_cv1`: lognormal, CV 1.
3. `lognormal_cv3`: lognormal, CV 3.
4. `zero_inflated_cv3`: zero with probability .8, otherwise lognormal of mean 10 and CV 3.

A lognormal of mean `m` and CV `c` is `m * exp(s Z - s^2 / 2)` with `s^2 = log(1 + c^2)`.
Each study's estimate is the treatment mean minus the control mean; its SE is
`sqrt(s_c^2 / n_c + s_t^2 / n_t)` from the arms' sample variances (ddof 1). The
descriptive log-ratio pool holds 100,000 lognormal CV 3 studies at 500 / 4,500 units.

## Replicates and targets

- K: 2, 10, 30, 50, 100, 300, 1000. K = 2, 10 and 30 re-measure v1's range under this
  design.
- Tau ratio: 0, .25, 1, 3; tau is the ratio times the pool's median SE.
- One replicate draws K studies uniformly with replacement from the pool and adds setting
  effects `theta_i ~ N(0, tau^2)` to their estimates; SEs are unchanged. One draw of study
  indices and standard Normal setting deviates serves every tau ratio at that K.
- Targets: the mean covers the pool's mean estimate `ybar_P`. The prediction covers
  `ybar_P + theta_new`, a fresh setting effect drawn independently of the K studies (the
  new setting's true effect). At tau = 0 both targets are `ybar_P`.
- Given the pool, replicates are independent draws from its empirical distribution and
  `ybar_P` is that distribution's exact mean, so the exact binomial bound below applies
  conditionally on the pool. The pool's own sampling error is about a tenth of the
  combined SE at K = 1000 (P = 100 K).
- An interval that is unavailable or not finite counts as not covering.

## Acceptance

- N = 224 primary checks: 4 families x 7 K x 4 tau ratios x 2 classes.
- Replicates: 20,000 per check, fixed. No rerun, extension or early stop.
- A check passes when its exact one-sided Clopper-Pearson lower bound on coverage, at tail
  `.05 / 224`, is above .94: at 20,000 replicates, at least 18,917 covered (observed
  coverage at least .94585).

## Rule

- A class passing every check at every K is measured to K = 1000 and has no upper limit;
  sets above 1000 get the interval plus a caution that they exceed the measured range.
- A class failing some check at some K is limited to the largest K in the grid below its
  first failing K. The failing cells are reported to the owner and a kata issue is opened.
- A failure at K <= 30 withdraws the class at every K: it invalidates v1's evidence under
  this design.
- Descriptive cells do not enter the rule.

## Why no limit above K = 1000

The difference estimates are unbiased for the pool mean and the setting effects have mean
zero, so the exchangeable mean's only coverage error is the `t` interval's error for a
mean of K independent draws from a fixed law with finite variance. Its leading term is
the skewness of that mean, which falls as `K^(-1/2)`, and the SE floor only widens the
interval. Coverage therefore approaches .95 as K grows; passing at K = 1000 bounds the
error above it. The prediction's variance bound converges to tau^2 under Normal setting
effects, where coverage tends to `1 - 2 x .0125 = .975`; at large K its coverage rests on
Normal setting effects, which the descriptive non-Normal cells measure and the product's
assumptions caution names. This is an argument, not a measurement: it assumes finite
third moments of the estimates and that study selection does not change with K.

## Production self-check

Before outcomes, for each family and K, two replicates from a dedicated stream are fitted
at each tau ratio by production `fit_mean(model="exchangeable")` and
`predict_new_effect`, and on the descriptive log-ratio cell by
`fit_mean(model="common")` and `fit_mean(model="exchangeable")`. Every bound must match the
vectorised campaign bound within `1e-9 * max(1, |bound|)`; any mismatch aborts the run
before an outcome is computed.

## Seeds

NumPy `Generator(PCG64(SeedSequence([seed, stream, family_index, index])))`, families in
the order above (index 4 is the descriptive log-ratio pool):

- Full run: seed `2026122001`. Dry run: seed `2026122002`.
- Stream 0: pool simulation, `index` = cell (0 for the log-ratio pool).
- Stream 1: study indices and Normal setting effects, `index` = position in the K grid,
  spawned into one child per batch of rows.
- Stream 2: non-Normal setting effects, same indexing as stream 1.
- Stream 3: the production self-check, same indexing.

Batches hold at most `max(64, 2,000,000 // K)` replicates.

## Dry run

A dry run uses the dry-run seed, full-size pools and 2,000 replicates per cell. It records
only wall time and peak traced memory per stage and writes no coverage, width or bias. The
projected full-run time is the measured pool and self-check time plus ten times the
measured replicate time. If the projection exceeds 8 hours, the controller asks the owner
before the full run; replicates stay at 20,000.

## Report

`calibration/reports/replication_synthesis_large_k.json.gz`, gzip JSON under 500 KB:
per-check counts (replicates, available, covered) with the lower bound, interval width
mean, median and 95th percentile, mean bias and empirical SD of the mean; pool summaries
(mean estimate, median SE, SD of estimates against RMS SE, by cell); descriptive cells;
the self-check record; the rule's verdict per class; and provenance: git commit, protocol
SHA-256 and the commit that last changed it, Python, NumPy and SciPy versions, wall time
and peak memory per stage. The full run refuses to start unless this protocol is committed
and unchanged in the working tree.
