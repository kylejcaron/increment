# Program track record: ten-minute check of three rules

Commit this protocol before generating any coverage outcome. `program_track_record.md`
failed one of its 252 required checks and showed that the two-group model's average is
unreliable when effects are skewed and test sizes differ. Three rules were chosen after
seeing those results; this check tries them on fresh draws:

1. **Average with monitored tests.** Unmonitored tests enter as measured. Monitored tests
   enter as the two-group model's posterior, fitted to the whole set. The two parts'
   variances add; the range is the estimate plus or minus 1.96 SE.
2. **Small groups.** Experiments whose smaller group has under 2,000 units are named in a
   caution.
3. **CUPED with unequal groups.** Under 1,000 units in the smaller group, use the
   unadjusted estimate. Otherwise a set of K tests may hold `m` such tests while
   `m^2 / K <= 100`; past that they use their unadjusted estimates.

It is sized to finish in about ten minutes on five cores. The data are simulated; it is
no guarantee for other outcomes, effects or stopping rules.

## Checks

| Part | Cells | Replicates | Passes when |
|---|---|---|---|
| monitored | 8 programs at K = 30 and 500, 30% monitored | 100 per cell, 800 per K | at each K, the exact two-sided 95% interval on pooled coverage lies above .90, and no cell covers fewer than 83 of 100 |
| small group | unadjusted, 4 outcome families, 4 allocations, smaller group 2,000, K = 10 and 30 | 200,000 | every lower bound is above .935 |
| unequal CUPED | 4 families, correlations .5 and .9, allocations 1:4 and 1:9, smaller group 1,000 and 2,000, at (m, K) = (100, 100), (173, 300), (316, 1000) | 200,000 | every lower bound is above .92 |

- Programs: `sparse_positive` at spread 1 and 3, `skewed_lognormal` at 1 and 3, `normal`
  at 1, `symmetric_sparse` at 1 and effects drawn from the model, all stopping only on a
  win; and `sparse_positive` at spread 10 stopping on either crossing. Looks, thresholds
  and the tenfold range of standard errors are those of `program_track_record.md`. The
  plain average is recorded on the same programs and is not a check.
- Pools are that protocol's, redrawn with this check's seed. In a mixed set, the `K - m`
  other tests are draws from the same pool with its bias removed.
- Lower bounds for the last two parts are one-sided Clopper-Pearson at `.01 / 128`.
- A failed check keeps its rule out of the track record.

A cell of 100 programs has a standard error near .025, so this check finds a range that is
clearly wrong in one kind of program; it does not separate .92 from .95 there.

Seed `2026122310`; the timing run uses `2026122311` and prints only wall time.
