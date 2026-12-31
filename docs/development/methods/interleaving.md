# Interleaved experiments: the method

`incr.Interleaved` reads an experiment in which every user saw two rankers' items in one merged list. Code: `increment/interleaving.py`, which builds on `joint_row` of `compare.py`.

**Notation.** For each of `n` users, `t_i` and `c_i` are the user's values for the other ranker and for control. `t̄`, `c̄` are their means, `d_i = t_i - c_i`, `D = t̄ - c̄`. `s_d²`, `s_c²` are the sample variances (divisor `n - 1`) of `d` and `c`, and `s_dc` their sample covariance. The variances of the two estimates and their covariance are `V_D = s_d²/n`, `V_c = s_c²/n`, `C = s_dc/n`. `q` is the `1 - α/2` quantile of Student's t with `n - 1` degrees of freedom (`1 - α` for one side).

## The comparison

One row per metric, of the other ranker against control.

| Number | Formula |
|---|---|
| difference | `D`, interval `D ± q √V_D`: the paired t test |
| lift | `D / c̄`, with the set of lifts `ℓ` not ruled out: `(D - ℓ c̄)² ≤ q² (V_D - 2ℓC + ℓ² V_c)` (Fieller) |
| p-value of no effect | that of `D / √V_D` against Student's t on `n - 1`: the paired t's |

The lift needs `c̄ > 0`; otherwise the row shows the difference (`nonpositive_mean`). When `c̄² ≤ q² V_c`, the set is not one interval with two ends. The lift stays, its ends are empty (`disconnected_interval`), and the row is tested on the difference, with the paired t's interval, p-value and finding. So the finding does not hang on which ranker is control. A set of lifts alone would read `inconclusive` there however small the p-value.

The p-value is the paired t's on every row, for two sides and for one (`alternative=`). Fieller's own one-sided p-value is the larger of that and `P(T > c̄/√V_c)`. Where the lift has two ends the second is below the level, so the row's finding is the same; but a selection reads p-values at stricter levels, where it would depend on which ranker is control.

**One exception.** When all users differ by the same amount, `V_D = 0`, there is no error to test against. With `c̄ > 0` the row has the lift and the difference and no interval, p-value or finding, with the reason `zero_relative_variance`. With `c̄ = 0` it has the difference only and reads `nonpositive_mean`. A paired t would give `p = 0` for a nonzero difference. `V_c` and `C` are set to 0 too, so that the lift does not carry an error from control alone.

**A lift without an error.** It is tested on the difference in the same way. When one ranker's values are the same multiple of the other's for every user, 0 included, the lift is exact and has no ends, while the difference has an error unless all users differ alike. The row then has the paired t's interval and p-value, and keeps the reason `zero_relative_variance` for the lift. So a ranker that earned nothing is found `worse`.

With `n < 2` the row reads `too_few_units`.

## The table

- **Absent rows.** A user with a row for one ranker only has 0 for the other, before any `cap=` or `floor=`, so an absent row and a written 0 are the same. A user with no row is not counted.
- **Yes or no** is compared by the same arithmetic on 0/1 values, so interval, p-value and verdict are one test's. This is the large-sample sign test. With few users whose two values differ it is too sure of itself, so a note `approximate_t` goes on the metric when fewer than 20 differ (unless `V_D = 0`, where nothing is tested), and on the result below 20 users. An exact test with an interval of its own is row 31 of `docs/development/later.md`.
- **Whole numbers only.** A mean with a value that is not a whole number, as given and before any `cap=`, has no numbers (`not_a_count`). A count is bounded in practice; an amount often has a few very large values, with which this test can raise too many false alarms. The check stops amounts with decimals, not amounts in whole cents.

## The check and the verdict

`first_picks` counts, for each ranker, the competing pairs in which its item was placed first. The two counts are tested at one half by the arm-size check of [`srm_health.md`](srm_health.md) §2.1 (independent draws, always valid: a fair merge is flagged at most 1 time in 1,000). An alarm blocks with `allocation_mismatch`. Without `first_picks` the arms are not counted and the rows are the same, but no verdict can be `pass`: `allocation_not_checked` is named, and a primary that is inconclusive or worse still blocks.

## What the tests hold it to

`tests/test_interleaving.py`: against SciPy's `ttest_rel`, for a two-sided count the difference, its standard error, interval and p-value, and for a yes or no and for one side the p-value; each end of the lift's set against the closed form, where `(t̄ - (1 + ℓ) c̄) / √(V_t - 2(1 + ℓ) V_tc + (1 + ℓ)² V_c)` equals `±q` (`V_t`, `V_tc`, `V_c` the variances and covariance of the two means).

## What the simulations hold it to

`scripts/simulate_interleaving.py` draws users and clicks from a known model, for equal rankers and for four worlds that differ in how far apart the rankers are, under the `place` and `top` click models. The results are in [how it was checked](../../guides/interleaving.md#how-it-was-checked). The equal rows hold the false-winner rate and the interval's coverage to their bars. The faults hold the first-pick check and the log to what the verdict does with each. A fault that the verdict passes is a gap in the check, and that page lists it.

## What it does not combine with

Refused before data is read: `by=`, `exposed=`, `date=`, `trend=`, `sequential=`, segment correction, ratios, retention, quantiles, custom statistics, long-term metrics, covariates, priors, `days=`, `method=`, margins (so guardrails) and `missing="skip"`. Refused when the table is read: saved totals, `incr.Exposures`, other than two rankers, two rows for one user and ranker. `incr.sample_size` does not size it. `role`, `better`, `alternative=`, `alpha=`, `fdr=`, `cap=`, `floor=` and saving work.
