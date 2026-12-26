# Effect models and targeting: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when it models how an effect varies with what is known of a unit before the experiment, checks that model on units it never saw, and turns it into a rule for whom to treat. "Ran" means today's package was run and the result compared; "read" means the code says so. Where a document and the code disagree, the code and the saved results win.

**File keys** (`increment/`): `cat` cate.py · `fit` estimation/cate.py · `tgt` estimation/targeting.py · `dep` estimation/_deployment.py · `cf` estimation/crossfit.py · `enc` estimation/_adjust/encoding.py. "Observational §x" is a section of `pilot/features/observational/method.md`.

**Notation.** `n` units, `y` the outcome, `d` 1 for treatment and 0 for control, `K` clusters, `m_g` units of cluster `g`. `w_i` the weight of a unit: 1, or `1/m_g` when clusters count alike (`weigh="clusters"`; today `cluster_weight="equal"`). `Phi^-1`, `t^-1_df` quantiles by the upper tail. Every number is in the metric's own units; nothing here is a lift.

## 1. The data

One row per unit: `y`, the arm, an id, optionally a cluster, and covariates measured before the experiment. Exactly two arms: control and one other; more are refused, because a second treatment would be pooled into the first (`cat:285-304`). A conversion is its 0 and 1. A ratio and a quantile are refused (`cat:217-221`): the first needs a model of the denominator, and the second would be a mean under another name.

A covariate is a number (a truth value is 0 or 1) or a category. It is named to say how the effect varies (`vary_by`, today `interact`) or only to narrow the error (`adjust`). One named in both counts once, as `vary_by`. No covariate may be the outcome's column (`cat:213-216`), the cluster (`cat:265`) or missing in any row. When clusters were randomized each lies in one arm; under an observational design one may hold both.

## 2. The model (`fit:1290-1533`)

Lin's (2013) regression of `y` on the arm, the covariates and their products with the arm:

`y = b0 + b1 d + M b2 + d (B - Bbar) b3 + error`

`M` holds the columns of all covariates, in the order `adjust` then `vary_by`; `B` those of `vary_by`. `Bbar` is their mean weighted by `w`. So `b1` is the average effect, and `b3` how the effect changes with a column.

**Columns, learned on the rows of the fit only.** A number: `z = (x - mean) / sd`, `sd` with `n - 1`; refused when `sd` is 0. With knots at `k_j` also `max(z - (k_j - mean)/sd, 0)`: the slope may bend at each. A whole number `k` of knots puts them at the quantiles `1/(k+1) ... k/(k+1)` (linear interpolation, numpy's default). A category: a 0/1 column for each level but the commonest, levels by falling frequency, ties by label; one level is refused. A level unseen in the fit reads as the commonest one.

**The design may not be too wide:** refused when 10 times the columns of `M` and `B` together exceed `n` (`fit:1382-1384`).

### 2.1 Units assigned one by one: HC2

1. `y` less its first value, so that a large level rounds nothing; the level returns to `b0` alone.
2. *Prune* the Gram matrix `Z'Z` from left to right by an incremental Cholesky factor: a column stays if its variance given those kept exceeds `1e-8` times its own diagonal. `1` and `d` must stay. A pruned column has no coefficient and is named (`fit:264-318`).
3. *Thin levels* among the kept columns: a level of a product column with fewer than 2 units in either arm is refused; one of `adjust` with fewer than 2 units in all. Otherwise a unit is fitted exactly and its error is far too small.
4. `b = (Z'Z)^-1 Z'y`, `e = y - Zb`, `h_i` the leverage. Refused when a leverage reaches `1 - 1e-8`, or when every `e` is within the rounding of 2.2.6: a copy of the outcome among the covariates (today answers with an error of about 1e-15).
5. `V = (Z'Z)^-1 [sum z_i z_i' e_i^2 / (1 - h_i)] (Z'Z)^-1`, on `n - p` degrees of freedom.
6. Without covariates the error is Welch's: `sqrt(s_1^2/n_1 + s_0^2/n_0)`; refused when it is 0. It is shown so that a reader sees what the covariates bought.
7. *Does the effect vary at all?* `W = b3' V33^-1 b3`, chi-square on its number of columns.

### 2.2 Clusters: scores summed by cluster (`fit:1125-1188`)

1. Weighted least squares with `w`, `y` less its first value. Nothing is pruned: a design without full rank is refused.
2. `s_g = sum over g of w_i e_i z_i`; `V = K/(K-1) (Z'WZ)^-1 [sum s_g s_g'] (Z'WZ)^-1`; `t` on `K - 1`. Every cluster counts, both arms together.
3. *A direction one cluster alone supports.* With `L L' = Z'WZ`, an eigenvalue of `L^-1 (sum over g of w z z') L^-T` within `128 eps max(n, p)` of 1 marks a direction of the coefficients that only `g` informs: its error is spurious. Refused when `b1`, any of `b3`, or the effect asked for depends on it (inner product above `1e-9` of the loading's length).
4. The error without covariates: the same on `[1, d]`.
5. *Does the effect vary?* `W/q` against `F(q, K-1)`; refused when `V33` has not full rank.
6. Refused when an error is not above 0, or when all residuals are within the rounding of the solution: `8 max(n,p) eps` times the products that made them.

### 2.3 Reading it

The effect at a point `x` is `a'b`, `a` having 1 for `d` and `B(x) - Bbar` for the products; its variance is `a'Va`, its interval `t` on the degrees of freedom above. The difference between two points is the same with `a(x) - a(x')`. The *predicted effect* (score) of a unit is `a'b` at its covariates, by the columns learned in the fit.

## 3. Two halves

The model that ranks and the units it is judged on must be different units, otherwise the best group looks good by construction: with no heterogeneity at all the top fifth reads 2.9 times the true effect (`cat:813-818`).

**By id** (`tgt:909-928`). A unit is held out when `crc32(id as UTF-8 text)` is odd; with clusters, when that of its cluster is. No seed. `validate` and a rule with one fixed share use it. Each half needs 2 units of each arm.

The model of §2 is fitted on the other half. What follows uses held-out units only.

## 4. What each held-out unit says of the effect

**Randomized** (`tgt:949-972`): `psi_i = (y_i - ybar)(d_i - dbar) / (dbar (1 - dbar))`, means weighted by `w`. Its mean given `x` is the effect at `x`, drawn toward the average by `1/(n-1)`, which keeps every ranking.

**Observational** (`tgt:999-1083`): `psi_i = m1 - m0 + d (y - m1)/e - (1 - d)(y - m0)/(1 - e)`, `e` the chance of treatment and `m1`, `m0` the outcome in each arm, all three predicted from the design's covariates by the default models of Observational §2.6. The unit's own row never fits them:
- without clusters: 5 folds *within the held-out half*, dealt with seed 0 and stratified by arm (§8.2);
- with clusters: fitted once on the units the effect model was fitted on;
- while choosing a share (§7): on the other folds.

A unit with `e` below `min_overlap` or above `1 - min_overlap` refuses the call, or is left out with `trim=True`; then every number is about the units left. Refused when trimming empties an arm, or, where whole clusters are treated, takes part of a cluster. The design's own rule for missing covariates must be `"refuse"`, and it may not set `max_imbalance` (`cat:236-256`).

## 5. The checks, without clusters

`s` is the predicted effect of a held-out unit, `m` their number, intervals Normal and two-sided.

**The average effect:** `mean(y | d=1) - mean(y | d=0)` with Welch's error; observational: `mean(psi)` with `sd(psi)/sqrt(m)`.

**Groups.** Cut at the quantiles `1/G ... (G-1)/G` of `s` (numpy's default); a unit at a cut is in the lower group, so equal predictions stay together and a group may be empty. In each group the average effect as above, at level `alpha/G`.

**Does the ranking hold?** (Yadlowsky and others 2021.) Sort by `s` from the top; `TOC(j/m) = mean(psi of the top j) - mean(psi)` says how much more the top `j` gain than all. Its area is

`T = (1/m) sum_i m W_i psi_i`,  `W_k = (1/m) (sum_{j>=k} u_j / j - mean(u))`, centred once more,

with `u_j = 1` (AUTOC) or `u_j = j/m` (Qini); equal predictions share the mean of their `W`. Error: the `sd` of the `m W_i psi_i` over `sqrt(m)`. One-sided: `p = P(Z > T/se)`, and 1 when the error is not above 0. **The check passes when AUTOC's `p < alpha`.** Qini is shown beside it and decides nothing.

**Who they are.** For each covariate of the model, and each level of a category among the held-out units, its mean in the top group less that in the bottom group, Welch's error, level `alpha` over the number of such rows.

## 6. The checks, over clusters

### 6.1 A mean, a difference and a ranking

*Mean* of `v`: `vbar = sum w v / sum w`. Cluster `g` moves it by `u_g = sum over g of w_i (v_i - vbar) / sum w`; `se = sqrt(K/(K-1) sum u_g^2)` on `K - 1`.

*Difference of two means* `a - b` (`tgt:2999-3074`): when no cluster is in both, `se^2 = se_a^2 + se_b^2` with Welch's degrees of freedom from `K_a - 1`, `K_b - 1`. When one is, `u_g = u_g^a - u_g^b` over all `K` clusters of either, on `K - 1`.

*Ranking.* Distinct predictions, from the top, make blocks of mass `p_b` (sum 1), with `Q_b` the mass up to and with the block and `a_b = Q_b - p_b`. A block's rank weight is the average over its mass of `-ln q - 1` (AUTOC) or `1/2 - q` (Qini):

`r_b = -ln Q_b - (a_b/p_b) ln(1 + p_b/a_b)` (the second term 0 for the top block), or `(1 - Q_b - a_b)/2`.

`T = mean of (r_b - rbar)(psi - psibar)`, weighted. This is the integral of the weighted TOC with ties interpolated; copying every unit changes nothing.

*Cuts.* The quantile `q` of the predictions is the least value whose cumulative weight share, raised by the rounding `(4n + 8) eps`, reaches `q`.

### 6.2 How sure: the more careful of two resamplings

The average effect has the plain interval, `t` on the degrees of freedom of 6.1. For AUTOC, Qini, each group and each covariate row, two intervals are made with *everything recomputed*: `psi` (randomized), the cuts, the ranking. Models stay as fitted. The interval shown runs from the lower of the two lower ends to the higher of the two upper ends; the `p` is the larger.

**Bootstrap-t** (`tgt:3403-3492`). Draw held-out clusters with replacement `B` times (§8.3). A cluster drawn `c` times counts as `c` clusters. With `T*`, `s*` of a draw and `T`, `s` of the data (`s` from 6.1; for a ranking the error of the mean of its products): `r* = (T* - T)/s*`, taking `s` where `s*` is missing or 0. Tail `tau = alpha / (2 F)`, `F` the number of rows in the family (1 for the rankings, `G`, the covariate rows), `k = floor((B + 1) tau)`: the interval is `T - s r*_(k-th largest)` to `T - s r*_(k-th smallest)`. `p = (1 + #{r* >= T/s}) / (B + 1)`, one-sided. The error shown is the `sd` of the `T*`.

**Delete a cluster** (CV3): `se = sqrt((K-1)/K sum (T - T_(-g))^2)`, `t` on the smallest stratum's clusters less 1, at the same tail; `p` one-sided.

**No draw is ever thrown away.** If one of them has no value for a row, the row has no interval.

**Many clusters.** Deleting each in turn costs the square of their number. Above 1,000 held-out clusters only the bootstrap is used; the two agree ever closer as clusters grow. Today deletes at any number.

### 6.3 When a number is missing

| Row | Condition, first that holds | What is missing | Today's reason |
|---|---|---|---|
| group, covariate | no unit in the group (either end group, for a covariate) | all | `empty_group` |
| average, group | an arm has fewer than 2 clusters there; observational: fewer than 2 in all | error, interval | `insufficient_clusters` |
| covariate | either end group has fewer than 2 clusters | error, interval | `insufficient_clusters` |
| ranking | a held-out arm has none, or 1, cluster; observational: fewer than 2 in all | error, interval, p | `empty_arm`, `insufficient_arm_clusters`, `insufficient_clusters` |
| ranking | every prediction is the same | the same | `degenerate_rank_distribution` |
| any | the error of 6.1 is 0 | the same | `degenerate_cluster_variance` |
| any | a draw leaves an arm (observational: every cluster) out of the row | the same | `bootstrap_empty_arm`, `bootstrap_insufficient_clusters` |
| any | all draws give the same value | the same | `bootstrap_zero_variance` |
| any | a stratum has fewer than 2 clusters, or a deletion leaves the row without a value | the same | `insufficient_clusters`, `jackknife_unavailable_replicate` |
| any | `(B + 1) tau < 1`: the draws cannot resolve the level | interval only | `bootstrap_tail_resolution` |

A ranking without a `p` does not pass. Without clusters a group with fewer than 2 units in an arm has no effect or error; today shows NaN and no reason. A number that has a value but no error, such as a group of one observational unit or a ranking within one cluster, keeps the value.

## 7. The rule

**The cut.** For a share `f`: treat a unit when `s >=` the quantile `1 - f` of the held-out predictions (numpy's; over clusters that of 6.1). `f = 0` treats nobody and `f = 1` everybody. Equal predictions stand together, so the share reached can be larger than `f`; it is shown.

**Whole clusters** (`dep:115-159`). Average the predictions in each cluster, sort from the top, ties by id. Means within `1e-12` of the largest are ties: clusters with the same mix of units differ by rounding alone, and today that rounding orders them. Take clusters while the share taken, in units or, when clusters count alike, in clusters, is at most `f`; stop at the first that does not fit, even if a later one would.

**What it is worth**, on the held-out units, only when the check of §5 or §6 passes: the average effect among those the rule treats, and that less the average effect of all, `mean(psi of the treated) - mean(psi)`. Points only: the same units opened the gate, so given that it opened the values run high, and no interval at `alpha` would hold. When the check fails the answer is to treat all alike. Refused when the treated hold fewer than 2 units of an arm, with clusters fewer than 1 (today then says to treat all alike although the check passed).

**On new units.** Predictions by the columns, coefficients and centres of the fit; then the same cut, a number fixed on the held-out units, or for whole clusters the same budget on the new batch.

**Choosing the share** (`tgt:2294-2616`). Shares given beforehand, `cost` per treated unit in the metric's units, `J` folds, a seed.
1. *Outer half:* half of each arm's units (or clusters) is set aside by §8.1.
2. *Inner folds:* the rest is dealt into `J` folds by §8.2, each with 2 units of each arm.
3. For each fold: the model of §2 from the other folds predicts its units; the share `f` is cut within the fold; `psi` within the fold (observational: models from the other folds; units trimmed there leave the inner half).
4. *Net benefit* of `f`: the mean over the inner units (weighted by `w`) of `psi - cost` where treated and 0 elsewhere. The largest wins; the smallest share among equals.
5. The model is fitted again on the whole inner half, and §4 to §7 run once on the outer half with that share.

Today also gives each share that was *not* chosen an interval, and the chosen one none, because the best of several is too good by being chosen. When every share has a net benefit of 0 or less, today still returns the largest one.

## 8. Draws

All from numpy's `default_rng(seed)`, `Generator.shuffle` and `Generator.choice`. Keys are the ids as text, or the cluster ids, sorted as text; so row order changes nothing.

1. **Halves** (`cf:288-341`). For control, then for treatment: the arm's keys in sorted order, shuffled; the first `round(k/2)` (half to even) are set aside. Then the clusters that hold both arms, shuffled together, each placed by Observational §9's rule for them, on two sides.
2. **Folds** (`cf:344-405`). The same order of shuffles; the arm's shuffled keys are dealt `0, 1, ..., J-1, 0, ...`; then mixed clusters by the same rule. Refused when an arm has fewer than `J` keys.
3. **Bootstrap** (`tgt:3266-3274`). Strata: the arms in the order of their first cluster (sorted by id) when units were randomized and every held-out cluster is in one arm; otherwise one. For each draw, for each stratum, `choice(its clusters in order, size=their number, replace=True)`. `B` is 999 and the seed 0 unless given.

The share is chosen with one seed and the clusters drawn with another today; here one `seed` does both. A simpler order, for later: no strata of shuffles, one permutation of all keys, folds by position in each arm; and `rng.multinomial` for the bootstrap, whose draws need no lookup.

## 9. Refusals

| Condition | Today's code | Protects |
|---|---|---|
| the metric is not declared · a ratio · a quantile | `cate.metric_declared_source` · `cate.does_support_ratio` · `cate.cate_supported_quantile` | request |
| a rule for a metric whose good side is not higher | `cate.policy.direction` | validity |
| a design neither randomized nor observational; a model (`fit`) under an observational one | `cate.identification.*` | validity |
| `max_imbalance` set; missing covariates other than refused | `cate.identification.unsupported_*` | unfinished |
| control absent; not exactly two arms | `cate.control_arm_present`, `cate.contrasts_exactly_two` | validity |
| a covariate is the outcome or the cluster | `cate.covariate.is_outcome`, `cate.cluster.covariate_conflict` | validity |
| a missing or infinite outcome or covariate; a date as a covariate | `estimation.cate.*nulls*`, `estimation.targeting.adjustment_dtype` | hygiene |
| a covariate that is constant, or has one level, in the rows of a fit | `estimation.cate.design.*` | validity |
| knots on a category; fewer than 1; not increasing; not finite | `estimation.cate.covariate.*` | request |
| §2: too wide, thin level, leverage, no variation, rank, one cluster's direction, fewer than 2 units an arm or 2 clusters | `estimation.cate.*` | validity |
| §3, §7: a half or a fold with fewer than 2 units of an arm | `half_split_holds`, `validation_fold_holds` | validity |
| §4: overlap | `estimation.targeting.overlap.*` | validity |
| a share outside 0 to 1; shares empty or repeated; fewer than 2 folds, groups or draws; `alpha` outside 0 to 1 | `estimation.targeting.*` | request |
| equal weights, or a rule for whole clusters, without clusters | `equal_weighting_without_cluster`, `deployment_cluster_ids_required` | request |
| units one by one where the intervention is by cluster | `unsupported_unit_deployment` | validity |

Which wins with two faults: the metric and design, then the options, then the data, then the fit; the training half before the held-out one.

**A note, no refusal:** units with a level that a model of §4 never saw count as its commonest one.

## 10. Numerical care that changes a shown number

- Centre the outcome on its first value before any sum (§2, §6.1); at an offset of 1e15 raw sums lose the effect.
- A set of contributions that is zero but for rounding must read "no error", not a tiny one: today settles it in rational arithmetic when all lie within `(8n + 16) eps` of the absolute sums. Settling it by `8 n eps` times the largest value alone gives the same rows on every saved call.
- The tail share `k` of 6.2 is exact today (`Fraction`): `(B + 1) alpha / (2F)` can sit on a whole number, such as `200 * 0.05 / 10 = 1`.
- The `p` of 6.2 is rounded up to the next float today; relative 1e-16, not carried.

## 11. Where documents and code disagree, and today's defects

1. `validate_cate` says a bootstrap's options are "recorded on results"; without clusters they are ignored without a word. Ran: `options.bootstrap`.
2. The policy's bootstrap over clusters (999 refits of the cut) feeds no number anyone sees: the rule shows points only. Its one trace is a reason code beside a value that stands. Read, `tgt:4010-4133`.
3. `predict` returns the treated units of a rule whose check failed, without a word. Ran: `four.null`.
4. Without clusters an empty group is NaN without a reason. Ran: `four.categorical`.
5. Outcomes near 1e153 end in a model-validation error. Ran: `edges.scales`.
6. `interact="spend"` is read letter by letter. Ran: `refuse.types`.
7. A saved rule can be edited to recommend what its own evidence denies. Ran: `saved.rule_refused`.
8. The array functions and the public ones refuse the same fault under different codes.
9. A covariate that copies the arm gives every held-out unit the same prediction but for rounding; the check then passes on that rounding, `p = 0.0006`. Ran: `refuse.design_shape#34`, `directed.arm_as_covariate`.
10. At a level of 1e12 the held-out scores are formed before centring: `p = 0.00433` where exact arithmetic gives `0.00396`. Ran: `edges.offsets#50`, `edges.integers#2`, checked in fractions.
11. A repeated call on a definitions experiment without an end fails (the reader's; `defects-today.md`).

## 12. Not carried

The list with what a user loses is in the report (`core/reports/targeting.md`): shrinkage of the products (`ard`), scores of one's own, the array functions, models without `vary_by`, the roster of held-out units, counts of failed draws, intervals of the shares not chosen.
