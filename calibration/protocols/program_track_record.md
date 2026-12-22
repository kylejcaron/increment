# Program track record: the average, the next experiment and the model's average

Commit this protocol before generating any coverage outcome. It decides whether a
program's track record may show three ranges, and sets two limits it applies:

- (a) the plain average of the included experiments
  (`average_of_included`): equal-weight mean, `SE = sqrt(sum se_i^2) / K`, Student t
  with Satterthwaite degrees of freedom;
- (b) the next-experiment range (`fit_program_effects(...).next_effect()`);
- (c) the model's average (`fit_program_effects(...).average_effect()`), which the
  track record shows instead of (a) when the set holds monitored tests;
- `SMALL_GROUP`, the smaller-group size below which an experiment is named in the
  small-group caution, and `CUPED_UNEQUAL_LIMIT`, the largest number of CUPED tests with
  unequal groups an average may hold before they use their unadjusted estimates.

It also measures, never as pass/fail, the mean range `combine` gives today
(`fit_mean(model="exchangeable")`, as `synthesize` uses it) on the same programs, so
the guide can quote it. The data are simulated; coverage here does not establish a
guarantee for other outcome laws, arm sizes, effect laws, stopping rules or for
experiments chosen by their results.

## Part 1: the plain average on unit-level pools

### Pools

One pool of P = 50,000 experiments per cell, simulated at the unit level with true
effect zero (both groups draw from the same law). Cells:

- Outcome families of `replication_synthesis_large_k.md`, in its order: `normal`,
  `lognormal_cv1`, `lognormal_cv3`, `zero_inflated_cv3`.
- Smaller group of 200, 500, 1,000, 2,000 or 20,000 units.
- Allocation (control : treatment) 1:1, 1:4, 4:1, 1:9, as multiples of the smaller group.
- Estimate:
  - unadjusted: treatment mean minus control mean, SE from the groups' sample variances
    (ddof 1), Welch-Satterthwaite degrees of freedom; units drawn by the large-K
    campaign's `_arm`. Every allocation.
  - CUPED: production's scalar CUPED (`cuped_first_stage`, checked against `run()` by
    `replication_synthesis_adjusted.md`) on a pre-period covariate X of the same law as
    the outcome Y, joined to it by a Gaussian copula of correlation .5 or .9 on the
    underlying Normals (for `zero_inflated_cv3`, the two zero indicators are joined by a
    second copula of the same correlation). Degrees of freedom are Welch-Satterthwaite on
    the groups' adjusted variance parts; those parts must reproduce production's SE to
    `1e-12` relative or the run aborts. Allocations 1:1, 1:4 and 1:9.
- 80 unadjusted and 120 CUPED cells, 200 in all, indexed in the order above
  (unadjusted: family, then allocation, then size; CUPED: correlation, family,
  allocation, size).

An experiment whose estimate, SE or degrees of freedom is not finite, or whose SE is
zero, is dropped from its pool and counted.

### Bias and centring

An unadjusted estimate is exactly unbiased and CUPED at equal groups is unbiased by
symmetry, but CUPED with unequal groups is not: the slope pools the groups by `1/n`,
and with skewed outcomes its error correlates with the groups' covariate means. That
bias is what limits the number of such tests. Each pool is centred so its mean equals
the estimate's bias:

- unadjusted: `y_i - mean(y)` (bias zero);
- CUPED: `y_i - mean(y) + b`, where `b = mean(y) - c . mean(Z)` is the control-variate
  estimate of the bias from `Z = (unadjusted estimate, treatment minus control covariate
  mean)` of the same units, both of exact mean zero, `c` their least-squares
  coefficients. Its sampling error is far below the pool mean's.

Given the pool, replicates are independent draws from its empirical law with mean `b`,
so the binomial bounds below hold conditionally on the pool. The truth is zero.

### Replicates

- K: 2, 5, 10, 30, 100, 300, 1000.
- 200,000 replicates per cell and K, fixed: coverage of .946 then passes a .94 check with
  probability above .99. One replicate draws K experiments uniformly
  with replacement from the pool and computes (a). An interval that is unavailable or
  not finite counts as not covering.
- Effects are additive shifts of the treatment group. Adding `theta_i` to the outcome
  shifts experiment i's estimate (unadjusted or CUPED) by exactly `theta_i` and leaves
  its SE and degrees of freedom unchanged, so (a)'s error, `mean(y_i) - mean(theta_i)`,
  does not depend on the effects. Every law and spread of effects therefore gives the
  same coverage as true effect zero, and one check per cell covers every law.
- Beside each cell: the single-experiment coverage of the pool (the share of its
  experiments whose own 95% Welch interval covers zero), mean bias and empirical SD of
  the average, and interval widths (mean, median, 95th percentile).

### Checks

From K = 10, every cell and K is a check, 1,000 in all (200 cells x 5 K):

| Kind | Cells | Checks | Passes when the lower bound is above |
|---|---|---|---|
| `gate` | unadjusted, every allocation, and CUPED 1:1, smaller group 2,000 or 20,000 | 240 | .94 |
| `small_group` | the same, smaller group 200, 500 or 1,000 | 360 | .94 |
| `cuped_unequal` | CUPED 1:4 and 1:9, every size | 400 | .92 |

K = 2 and 5 are measured (400 cells).

## Part 2: monitored programs, plain average and `combine` (measured)

Programs are simulated as estimates and SEs; no units are needed.

- A test's full-length SE is `exp(U)`, `U ~ Uniform(-log(10)/2, log(10)/2)`: a factor of
  10 around a median of 1. It has five equally spaced looks; at look `j` its estimate is
  `theta + se W(j/5) / (j/5)` for a Brownian motion `W`, with SE `se / sqrt(j/5)`.
- Monitoring: each test is monitored with probability 0, .1 or .3. A monitored test stops
  at the first of looks 1 to 4 whose z exceeds 1.96 in absolute value (`either`) or
  exceeds 1.96 (`win`), and reports that look's estimate and SE; otherwise it reports
  look 5. Configurations: none; 10% either; 10% win; 30% either; 30% win.
- True effects `theta_i` (and a new one, `theta_new`) of mean zero and SD `spread` times
  the median SE: `normal`, and the large-K addendum's `skewed_lognormal`, `student_t3`,
  `sparse_positive` (5% big winners) and `symmetric_sparse`, each at spread .5, 1, 3 and
  10; `zero` (every effect zero); and `model`: drawn from the two-group model with its
  hyperparameters drawn from its prior, `mu ~ N(0, a^2)`, `(s, b)` two HalfNormal(`a`)
  draws sorted, `p ~ Uniform(0, 1/2)`, `a = 3 median(planned SE)`.
- K as in Part 1; 20,000 replicates per cell. Classes: (a) with a Normal reference
  against `mean(theta_i)`, and `combine`'s mean against `mean(theta_i)` and against the
  law's mean (zero, or `mu`). The share of tests stopped early is reported.
- 22 programs x 5 configurations x 7 K = 770 cells, never pass/fail.

## Part 3: the two-group model

Programs as in Part 2. Each replicate fits `fit_program_effects(y, se)` and records
`average_effect()` against `mean(theta_i)` and `next_effect()` against `theta_new`, plus
(a) and `combine`'s mean on the same programs. A fit that refuses with a coded error
counts as not covering for both ranges.

### Checks

Effects drawn from the model, 30% of tests monitored, stopping only on a win:

- `next`: K = 2, 5, 10, 30, 100, 300, 1000 (7 checks);
- `average`: K = 10, 30, 100, 300, 1000 (5 checks);
- 12 checks, 16,000 replicates each, fixed. A check passes when its lower bound is
  above .94.

Why this configuration. The model's prior scale is computed from the planned SEs here
and from the reported SEs in production; apart from that, stopping on an observed z is
ignorable for the model's posterior (the likelihood at the stopping look is
`N(y; theta, se^2)`), so a range drawn from the model should cover .95 under every
configuration, and the checks test the integration and that one difference. With 16,000
replicates, ranges covering exactly .95 pass all 12 checks with probability .96. One
configuration at every K takes most of the 8-hour, 8-core budget. Thirty percent
monitored and stopping only on wins stops a few to 15 percent of tests early, like
programs that sometimes stop tests, and it biases the plain average most, which is why
the model's average exists.

### Measured (300 replicates per cell, K = 10 to 1000)

- Effects drawn from the model at 10% either, 10% win and 30% either.
- Each fixed law (`normal`, `skewed_lognormal`, `student_t3`, `sparse_positive`,
  `symmetric_sparse`) at spread 1 and 3, 30% win.
- At K = 2 and 5 of the checked configuration, the model's average and the other
  classes; in every Part 3 cell, (a) and `combine`'s mean.

Cut to fit the budget, in this order: spreads .5 and 10 and the `zero` law for the model
(Part 2 measures the plain average there); the four other configurations for the fixed
laws; replicates of measured cells (300, a standard error of about .017 at coverage .9);
then the other configurations as pass/fail. No K was cut.

## Error rate and rule

- Part 1 spends .02 and Part 3 .03 of a family-wise .05, each equally across its checks:
  tail `.02 / 1,000 = 2e-5` and `.03 / 12 = .0025`. A check's lower bound is the exact
  one-sided Clopper-Pearson bound on its coverage at its part's tail. At 200,000
  replicates the bound exceeds .94 from 188,435 covered (.94217) and .92 from 184,497
  (.92248); at 16,000 it exceeds .94 from 15,124 (.94525).
- Pass: every `gate` check passes. A failed `gate` check keeps its range out of the
  track record until its cells have been examined.
- `SMALL_GROUP` = the smallest size `s` in 200, 500, 1,000, 2,000 such that every Part 1
  `gate` and `small_group` check with smaller group at least `s` passes; none when the
  2,000 checks fail.
- `CUPED_UNEQUAL_LIMIT` = the largest `K*` in 10, 30, 100, 300, 1000 such that every
  `cuped_unequal` check with K at most `K*` passes (lower bound above .92), over both
  allocations, correlations, families and sizes; 0 when a K = 10 check fails.
- An average of `m` unequal-group CUPED tests and `K - m` others is no worse than one of
  `m` such tests alone: with comparable SEs its bias is `m b / K` against an SE of about
  `se / sqrt(K)`, so the bias in SEs, `m b / (se sqrt(K))`, is largest at `K = m`. So
  the limit counts such tests, whatever else the set holds.
- Measured cells do not enter the rule.

## Production self-check

Before its outcomes, each Part 1 unit fits two replicates from a dedicated stream with
production `average_of_included`, and each Part 2 unit two with `average_of_included`
(Normal reference) and `fit_mean(model="exchangeable")`. Every bound must match the
vectorised bound within `1e-9 * max(1, |bound|)`; a mismatch aborts the run. Part 3
calls production for the model's ranges and uses the checked vectorised functions for
(a) and `combine`.

## Seeds

NumPy `Generator(PCG64(SeedSequence([seed, tag, i, j, l, m])))`, every key of length 6,
unused positions 0:

- Full run: seed `2026122210`. Dry run: seed `2026122211`.
- Tag 0: pool simulation, `i` = pool cell.
- Tag 1: Part 1 resampling, `(i, j)` = (pool cell, K index), one spawned child per batch
  of at most `max(64, 2,000,000 // K)` replicates.
- Tag 2: Part 2 programs, `(i, j, l)` = (program, configuration, K index), one spawned
  child per batch of at most `max(64, 400,000 // K)` replicates.
- Tag 3: Part 3 programs, `(i, j, l)` = (model cell, K index, batch); batches of 50
  replicates.
- Tag 4: self-checks, `(0, pool cell, K index)` for Part 1 and
  `(1, program, configuration, K index)` for Part 2.

Within a program draw: planned SEs, effects (for `model`: `mu`, the two scales, `p`, the
group of each effect, then its Normal), the Brownian steps, then the monitoring
uniforms. Draws do not depend on the number of workers or on the order units run in.

## Running and resuming

Each pool, each Part 1 and Part 2 cell and each Part 3 batch is a unit; its result is
saved to the work directory when it finishes and skipped when the run is restarted. A
work directory records the seed, mode and this protocol's SHA-256 and refuses another.
Workers run with BLAS limited to one thread.

## Dry run

The dry run uses the dry-run seed, full-size pools, 2,000 replicates per Part 1 cell,
1,000 per Part 2 cell and 4 per Part 3 cell and K. It keeps only wall time and memory per
unit and projects the full run from them; it writes no coverage, width or bias.

## Report

`calibration/reports/program_track_record.json.gz`, gzip JSON under 1 MB: every check
(counts, lower bound, threshold, pass); measured cells (counts, coverage, widths, bias
and SD of the plain average in Parts 1 and 2, share stopped early); pool summaries (bias, bias in median
SEs, median and RMS SE, SD, single-experiment coverage, dropped experiments); the tails;
the verdict (`passed`, failing checks, `small_group`, `cuped_unequal_limit`); core
seconds per part and peak worker memory; and provenance (git commit, protocol SHA-256 and
the commit that last changed it, Python, NumPy and SciPy versions). The full run refuses
to start unless this protocol is committed and unchanged in the working tree.
