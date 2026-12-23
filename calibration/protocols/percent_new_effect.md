# Percent scale and CUPED: ten-minute check of the new-effect ranges

Commit this protocol before generating any coverage outcome.

## Ranges

Each range covers when it holds the true effect of one new experiment drawn from the same
law as the set's. A range that is not given, or a fit that refuses with a coded error,
counts as not covering.

- **`combine`'s new setting**: `predict_new_effect(y, se)`, as `synthesize` calls it.
- **The track record's next experiment**: `fit_program_effects(y, se).next_effect()`, as
  `track_record` calls it.

Both are the production functions (`increment.estimation.replication_prediction`,
`increment.estimation.program_effects`).

## Classes

- **Percent, unadjusted.** `y` is each lift less its small-sample bias,
  `corrected_log_ratio(y, q_c, q_t)`, and `se = sqrt(q_c + q_t)`. The designs of
  `percent_scale.md`, with its pools and its rule for cells not drawn: fixed cells (four
  unit families and conversions at 2% and 10%; smaller group 200, 1,000, 5,000 and
  100,000; control to treatment 1:1, 1:4, 4:1, 1:9 and 9:1) and, per kind, one mixed
  design whose tests each come from a random drawn fixed cell of that kind.
- **CUPED on the percent scale** and **CUPED on the difference scale.** The 16 cells of
  `percent_scale.md` (the four families, covariate correlation .5 and .9, equal groups of
  1,000 and 5,000). Each cell has a pool of 20,000 groups of units with their pre-period
  covariate; a test pairs two random groups of the pool as control and treatment and takes
  production's CUPED estimate on the class's scale. A pair without an estimate is redrawn.

## Independent sets

Every set of a cell draws from the same pool, so a pool whose estimates centre a little
off zero would move every set alike. The target is therefore set by the pool itself:

- CUPED draws both groups of a test from one shared pool, so the pool's estimates are
  symmetric about zero and the target is the new effect.
- Percent cells with unequal groups draw their two groups from pools of different sizes.
  Their ranges are scored against the pool's implied target, the new effect plus `d`, the
  mean corrected lift over every analyzable pair of a control and a treatment group of
  the two pools, computed exactly. In a mixed design the new test's fixed cell is drawn as
  the set's are and its `d` is used. Equal groups share one pool and have `d` = 0 up to
  rounding.

Given its pool, each set is then an independent draw whose range covers with one fixed
chance. Coverage of the new effect alone, without `d`, and `d` in design standard errors
are recorded.

## True effects

A law's scale is its spread times the median design standard error over the design's
fixed cells: the unit CV of the kind over both groups for percent cells, the median
standard error of 20,000 random pairs of the pool for CUPED. True effects of the K tests
and of the new one are drawn together:

- `normal` at spread .5, 1 and 3;
- `model`: the two-group model with its hyperparameters drawn from its prior, as in
  `program_track_record.md`, with `a = 3` times the median design standard error;
- `skewed_lognormal`, `sparse_positive` and `symmetric_sparse` of
  `replication_synthesis_large_k_addendum.md` at spread 3.

A percent effect scales the treatment group's outcomes and is added to `y`; `q` is
unchanged. A CUPED effect is added to the estimate.

K = 30, 100, 300 and 1,000.

## Sets

- `combine`: per design or CUPED cell, law and K, 10 sets for percent and 64 for each
  CUPED class.
- Track record: a fit costs .1 to 4 seconds, so each set draws its design at random from
  the class's designs, and each class, law and K has 80 sets under `normal` and `model`
  and 30 under each other law.

## Pass rule

Sets are pooled over the laws a range assumes: `normal` at the three spreads for `combine`;
those and `model` for the track record. Bounds are one-sided 99.9% Clopper-Pearson lower
bounds on coverage.

- `combine`: for each class and K, the bound is above .93 (12 checks).
- Track record: for each class, pooled over the four K, the bound is above .92, and at each
  K more than 287 of its 320 sets are covered (3 checks). A fit costs too much to give each
  K the sets a bound of its own would need.

The check passes when all pass. Everything else is measured and reported.

## Recorded

- Per range, class, design or cell, law and K: sets, covered, ranges not given; for
  percent also covered without `d`, and `d` over the design standard error.
- Per check: sets, covered, lower bound, passed.
- Cells not drawn, seed, wall time, commit, protocol hash and versions.

## What a check of this size can show

- `combine` pools about 3,500 percent sets (about 118 designs) and 3,072 sets per CUPED class.
  The rule passes from about 94.3% to 94.4% coverage, so a range covering .95 passes with
  probability above .9. Single cells hold 10 or 64 sets and are recorded, not judged.
- The track record pools 1,280 sets per class. The rule passes from about 94% coverage, so
  a range covering .95 passes with probability above .9 in each class. At one K, 320 sets
  show only a clear shortfall: 287 covered (89.7%) or fewer puts an exact two-sided 95%
  interval below .93. A smaller shortfall at a single K can go unseen. Laws outside the
  rule have 30 sets per K and show only gross shortfalls.
- The model law for `combine` and the skewed and sparse laws for both ranges are
  measured, not judged.
- Scoring percent cells against the pool's target leaves out any bias the correction does
  not remove; coverage without `d` shows it.
- Adding the true effect to a CUPED estimate ignores how an effect would move the
  covariate slope.
- The data are simulated; the check is no guarantee for other outcomes, effects or sizes.

Seed `2026122340`; the timing run uses `2026122341`, draws a tenth of each cell's sets (at
least one) and prints only wall time.
