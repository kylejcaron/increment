# Replication synthesis: descriptive setting-effect addendum

This pre-registered addendum measures coverage under non-Normal setting effects.
The first descriptive run was invalidated after finding a collision between its
pool-generation and replicate RNG streams. This amendment separates those
streams, adds bounded replicate batches, and uses a new full-run seed; the
invalidated output is not evidence.
It is descriptive only: no coverage result changes a study-count limit or any
other acceptance rule. It uses the production-equivalent interval equations
already checked by `replication_synthesis_large_k.py` and the same outcome
pools and study-resampling design. The addendum runner is separate and does not
change that campaign's code, protocol, or outputs.

## Setting-effect laws

Each law has mean zero and variance one; its draw is multiplied by
`tau = tau_ratio * pool.median_se` before being added to study estimates.
Independent setting effects for the K studies and the new setting use the same
law.

1. `skewed_lognormal`: for `Z ~ Normal(0, 1)`,
   `(exp(Z) - exp(1/2)) / sqrt((exp(1) - 1) * exp(1))`.
2. `student_t3`: `T / sqrt(3)` for `T ~ Student-t(3)`.
3. `sparse_positive`: `a = -1/sqrt(19)` with probability 0.95 and
   `b = sqrt(19)` with probability 0.05. These probabilities and values give
   mean zero and variance one; the values are approximately -0.23 and +4.36.
4. `symmetric_sparse`: zero with probability 0.90 and each of
   `-sqrt(10)` and `+sqrt(10)` with probability 0.05. This has mean zero and
   variance one.

## Design

- Seed: `2026122005` for all measurement draws, using NumPy `PCG64` and
  `SeedSequence` streams indexed by a stream tag, family, K, and setting-effect law.
  Stream 0 generates pools; stream 1 resamples and draws setting effects. The tags
  prevent reuse of the pool-generation stream.
- Outcome families and unit-level study pool generation: exactly those of
  `replication_synthesis_large_k.py` (`normal`, `lognormal_cv1`,
  `lognormal_cv3`, and `zero_inflated_cv3`; 100,000 studies per family and the
  same fixed 1:1 and 1:9 allocation cells). The original campaign is not run or
  modified by this addendum.
- K: 2, 10, 30, 100, 300, 1000.
- `tau_ratio`: 1, 3, 10.
- Classes: `exchangeable` mean interval and `prediction` interval.
- Replicates: 20,000 per cell for K below 1000 and 4,000 per cell at K=1000.
  The smaller K=1000 count is fixed in advance to bound the added campaign's
  runtime; it is not selected from observed coverage.
- Each replicate samples K studies with replacement from the family pool,
  adds K setting effects, and evaluates both interval classes. The mean target
  is the pool's exact empirical mean. The prediction target is that mean plus
  an independent new setting effect. An unavailable or non-finite interval
  counts as not covering.
- The same sampled studies and setting-effect draws are reused across the
  three tau ratios by scaling the draws, so comparisons across ratios are
  paired.

## Report and dry run

The full report gives coverage (`covered / replicates`) for every
family × K × tau ratio × setting-effect law × class cell. It has no pass/fail
field, confidence-bound gate, verdict, or limit decision. Cells are descriptive
observations, not guarantees outside these simulated outcome families,
allocation cells, study-selection assumptions, and setting-effect laws.

`--dry-run` uses seed `2026122004`, full-size study pools, and 400 replicates
per cell (including K=1000). It computes interval bounds only to measure stage
wall time and peak memory, writes no coverage, and projects the full-run time
using the registered replicate counts. It writes only the timing report.

## Reproducibility

The runner is `calibration/replication_synthesis_large_k_addendum.py`. Run its
full measurement only after this protocol has been committed. The dry run is
available before that commit and is not a coverage run.
