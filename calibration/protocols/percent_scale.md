# Percent scale: ten-minute check of the data-based rule

Commit this protocol before generating any coverage outcome.

## The rule

Each unadjusted percent lift `y`, the log ratio of the arm means, is corrected to
`y' = y - (q_c - q_t) / 2`, where `q` is an arm's variance of its mean over its mean
squared. The bias left in an average of corrected lifts is judged by

`S = |-(2/3) Cov(y', q_c + q_t) + (7/12) mean(q_c^2 - q_t^2)| / SE`,

with the sample covariance across the set's experiments and `SE` the standard error of the
range being shown. These thresholds are fixed before any result:

| S | The range is |
|---|---|
| .05 or less | shown |
| above .05, to .15 | shown with a caution |
| above .15 | withheld; the point stays |

A set is flagged when `S` is above .05.

## Ranges

- **Average of these experiments** (the track record): `mean(y') +/- 1.96 SE` with
  `SE^2 = (mean(q_c + q_t) + V) / K` and
  `V = max(0, 2 Cov(y', q_t - q_c) + 1.5 mean(q_c^2 + q_t^2))`. Target: the mean of the
  set's K true lifts.
- **`combine`'s exchangeable mean**: `fit_mean(y', se, model="exchangeable")`; its
  interval scale is the `SE` of `S`. Target: the mean of the setting's true lifts, zero.
- Without the correction: `average_of_included(y, se)` with Normal references, and
  `fit_mean(y, se)`, on the same sets.

The correction, `S`, the average's `SE`, `fit_mean` and `average_of_included` are the
production functions (`increment.estimation.percent_effects`,
`increment.estimation.replication`).

## Experiments

- Outcomes: the four unit families of `replication_synthesis_large_k.md` (normal; lognormal
  of CV 1 and 3; zero-inflated, 80% zeros, positives lognormal of CV 3) and conversions at
  rates of 2% and 10%.
- Arms: smaller group 200, 1,000, 5,000 and 100,000; control to treatment 1:1, 1:4, 4:1,
  1:9 and 9:1.
- Each kind and arm size has a pool of 20,000 arms. Arms up to 9,000 units are drawn unit by
  unit; larger arms (20,000 to 900,000 units) sum arms of the 5,000-unit pool, merging
  centred moments. Conversions draw binomial counts. A test pairs a random control arm with
  a random treatment arm and adds its true lift to `y`, which is exact for an effect that
  scales the treatment group's outcomes; `q` is unchanged.
- A test production would give no percent lift (a zero mean, an arm without variation, or a
  log SE of .5 or more) is redrawn within its cell. A fixed cell whose random pairs are
  analyzable less than 90% of the time is not drawn and is listed with that share.
- Fixed cells: each kind, smaller group and allocation; true lifts Normal with SD .5 times
  the cell's design SE (the unit CV of the kind over both arms). 300 sets per K.
- Mixed cells, where sizes vary within a set: each test comes from a random drawn fixed cell
  of its kind. True lifts: Normal at 1 median design SE; and tracking size,
  `spread * median * (.5 z + sqrt(.75) e)` with `z` the standardized log design SE over
  those cells and `e` standard Normal, at spread 1 and 3. 600 sets per K.
- K = 10, 30, 100, 300 and 1,000.
- CUPED: equal groups of 1,000 and 5,000, the four families, covariate correlation .5 and
  .9, as in `program_track_record.md`; production's CUPED percent estimate, which is not
  corrected, from 20,000 tests of no effect per cell. True lifts Normal with SD .5 median SE
  are added to the estimate. 1,500 sets per cell and K; `combine`'s mean only.

## Pass rules

1. **Shown ranges cover.** For each range and K, pooled over the unadjusted cells, the sets
   with `S` at most .05 have a one-sided Clopper-Pearson lower bound on coverage above .94.
2. **Poor ranges are flagged.** A cell, at one K and for one range, whose exact two-sided
   95% interval on coverage lies below .90 has `S` above .05 in at least 95% of its sets.
3. **CUPED at equal groups.** At each K, pooled over the 16 CUPED cells, the lower bound on
   coverage is above .94. The largest K at which it and every smaller K pass is the limit
   for CUPED sets on the percent scale.

The 15 lower bounds of rules 1 and 3 are taken at .05 / 15 each. The check passes when
every rule passes. A failed rule keeps that range's limit as it is until the owner has seen
its cells.

## Recorded

- Per cell and range: sets, covered, covered without the correction, mean error in SEs with
  and without it, median `S`, sets flagged, and sets and coverage in each band of `S`.
- Per range and K: each band's share of sets, its coverage with and without the
  correction, and its share of ordinary sets, those of fixed cells with a smaller group of
  5,000 or more.
- Per CUPED cell and K: sets, covered, mean error in SEs, tests excluded from its pool.
- Cells not drawn, seed, wall time, commit, protocol hash and versions.

How often ordinary sets are cautioned or withheld is not a pass rule. A rule that cautions
or withholds often on ordinary data is reported to the owner as a finding.

## What a check of this size can show

- Rule 1 pools up to about 44,000 sets per range and K. With 28,000 low-`S` sets, a range
  covering .95 has a lower bound near .947, so the rule passes when pooled coverage is about
  .944 or more. It shows that shown ranges cover above .94 over this grid's mix of cells; it
  does not show it for each cell, whose 300 sets give a standard error near .013.
- Rule 2 tests only clearly poor cells: the interval lies below .90 when coverage is about
  .86 or less at 300 sets, or .87 at 600. A cell near .90 is recorded but not tested.
- Rule 3 pools 24,000 sets per K and passes at pooled coverage of about .945 or more; single
  CUPED cells (standard error near .006) are recorded, not judged.
- Adding the true lift to a CUPED estimate ignores how an effect would move the covariate
  slope.
- The data are simulated; the check is no guarantee for other outcomes, effects or sizes.

Seed `2026122330`; the timing run uses `2026122331`, draws a tenth of each cell's sets and
prints only wall time.
