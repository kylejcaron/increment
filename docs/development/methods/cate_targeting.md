# Effect models and targeting: the method

How `incr.targeting` models what the effect varies with, checks the model on units it never saw, and turns it into a rule that says whom to treat and what that gains. The first version of this note stated today's package (`increment/`, tag `answer-key-2026-12-25`), and the code was shown to match it (`pilot/evidence/core/reports/targeting.md`, sections 1 to 8). A review then found that its `confirmed` was read as "act on it" when it was not (`pilot/evidence/core/reports/review-targeting.md`). This version states the method since; §9 says what today does otherwise and §10 what is wrong in today's.

**Notation.** `n` units, `y` the outcome, `d` 1 for treatment and 0 for control, `s` the predicted effect. Every number is in the metric's own units; nothing here is a lift.

**One arithmetic.** Units may have been assigned in clusters. A unit without a cluster is a cluster of its own, `K` of them in all, and every error is that of sums over clusters.

## 1. The data

One row per unit: `y`, the arm, an id, optionally a cluster, and covariates known before the experiment. Exactly two arms; more are refused, because a second treatment would be pooled into the first. A conversion is its 0 and 1. A ratio and a quantile are refused: the effect on them is no mean of effects on units.

A covariate is a number (a truth value is 0 or 1) or a category. It says how the effect varies (`vary_by`) or only narrows the error of the model (`adjust`); one named in both is in `vary_by`. None may be the column of the outcome, the arm, the unit or the cluster, or have a gap. Clusters that were drawn lie in one arm each; where units chose, a cluster may hold both.

## 2. The model

Lin's (2013) regression of `y` on the arm, the covariates and their products with the arm:

`y = b0 + b1 d + M b2 + d (B - Bbar) b3 + error`

`M` holds the columns of `adjust` then `vary_by`; `B` those of `vary_by`; `Bbar` their means. So `b1` is the average effect and `b3` how the effect changes with a column.

**Columns, learned on the rows of the fit only.** A number: `(x - mean) / sd`, `sd` with `n - 1`; refused when that is 0. A category: a 0/1 column for each level but the commonest, by falling frequency, then label; one level is refused. A level unseen in the fit reads as the commonest. That is a rule for scoring tables, where one new level must not leave everybody without a score: `predict` warns and says how many units had one, and a check says how many of the held-out units did. The effect on one unit named by hand (§2.3) is refused instead: nothing is known of it, and the commonest level's interval would be far too sure. A number has one slope: for a bend, give a column that you transformed, or a category. Refused when 10 times the columns of `M` and `B` exceed `n`.

### 2.1 Columns that say the same

From left to right a column stays if its variance given those kept exceeds `1e-8` times its own square sum. One that does not has no coefficient and is named (`redundant_covariates`).

### 2.2 The error: HC2, and over clusters CR2

`y` is taken less its first value and divided by its largest, so that neither a high level nor a tiny or huge unit costs digits. With `L L' = Z'Z` and the whitened rows `u_i = L^-1 z_i`, `e = y - Zb`, and for a cluster `g`

`H_g = sum u_i u_i'`, `t_g = (I - H_g)^(-1/2) sum u_i e_i`, `V = L^-T [sum t_g t_g'] L^-1`.

A cluster draws the fit towards itself; the root undoes that. For a unit alone `H_g` is its leverage `h` and `t_g = u e / sqrt(1 - h)`, which is HC2. Degrees of freedom: `n - p`; over clusters `2 k - 2`, `k` those of the arm that has fewer, as they decide how well the error is known.

An eigenvalue of `H_g` within `1e-8` of 1 is a direction of the coefficients that `g` alone informs: its error is spurious. A number that rests on such a direction is refused, and named.

Refused too when every `e` is within `1e-12` of the size of the fit: a covariate copies the outcome.

### 2.3 Reading it

The effect at `x` is `a'b`, `a` having 1 for `d` and `B(x) - Bbar` for the products; its variance is `a'Va`. The difference between two points is the same with `a(x) - a(x')`. The *predicted effect* `s` of a unit is `a'b` at its covariates.

### 2.4 Does the effect vary at all?

Hotelling's test: with `W = b3' V33^-1 b3`, `q` slopes and `f` degrees of freedom, `W (f + 1 - q) / (q f)` against `F(q, f + 1 - q)`. Refused when `f < q`. With skewed values and unequal arms it finds variation too often (§8).

## 3. Two halves

The model that ranks and the units it is judged on must be different units: with no variation at all the best fifth of a model's own units looks 2.9 times as good as the average.

The clusters of each arm, in the order of a hash (`crc32`) of their ids as text, ties by the text, are dealt in turn to the two halves; clusters with both arms are placed by Observational §9. So each half has its share of each arm, the order of the rows changes nothing, and there is no seed to try again with. The model is fitted on one half; what follows uses the other.

## 4. Units that chose their arm

A held-out unit says `psi = m1 - m0 + d (y - m1)/e - (1 - d)(y - m0)/(1 - e)`: `e` its chance of the treatment and `m1`, `m0` the outcome in each arm, predicted from the design's covariates by the default models of Observational §2.6, or the user's own. They are fitted within the held-out half, on the other folds of `folds` (5), dealt as in §3, or on fewer when an arm has fewer clusters.

A unit with `e` below `min_overlap` or above `1 - min_overlap` refuses the call, or is left out with `trim=True`; then every number is about the others. `missing=` must be `"refuse"` and `max_imbalance` unset.

## 5. The checks

### 5.1 An effect

Among any units: the difference of the arms' means, each with the error `sqrt(k/(k-1) sum_g (sum over g of (y_i - ybar))^2) / m` over its `k` clusters and `m` units, Student's `t` with Welch's degrees of freedom. For units that chose: the mean of `psi`, the same error, `k - 1`. Without two clusters on a side there is a value and no interval, and a reason.

*Groups.* A unit's group is `floor(G b / n)`, `b` the units with a lower prediction; equal predictions stay together, and a group may be empty. Level `alpha / G`. *Who they are:* each covariate's mean in the highest and in the lowest group that has someone.

*Equal* means within `1e-12` of the largest prediction: rounding ranks nobody.

### 5.2 Does the ranking hold?

The weight of a unit is `r = -ln q - 1` averaged over the shares `q` from the top that its block of equal predictions covers. The mean of `r` times the effect is how much more the top of the ranking gains than all, averaged over all cuts (AUTOC; Yadlowsky and others 2021).

*Units that were drawn.* Take the average effect out: `y0 = y - (mean of its arm)`. `T` is the difference of the arms' means of `r y0` over its error by 5.1. **The arms are then drawn again 4,999 times**, as many clusters treated as were, and `p = (1 + #{T* >= T}) / 5000`. If everybody has the same effect this is exact, whatever the values, the shares and the number of clusters; dividing by the error keeps it near its level when the treated also vary more (§8). A normal approximation does not: with nine in ten treated and lognormal values it confirms 15% of rankings that are not there.

A draw needs sums alone: each cluster's `sum r y0`, its size, and their products. Beyond 1,000 clusters they are first thrown into 1,000 random handfuls, which are then drawn whole: a random union of random handfuls is a random choice of units. So a million units cost what a thousand do.

*Units that chose.* No draw took place, so nothing can be drawn again as it was. Its place takes the model of the choice: each unit chooses again with its own fitted chance `e`; under the hypothesis that everybody has the average effect its outcome under either choice is known, and so is its `psi`. `T` is the mean of `r (psi - mean)` over its error. Where every cluster chose as one, clusters choose again, by the mean of their chances. It rests on the model of the choice, as every number of such a design does. Re-pairing `psi` with ranks, or turning the sign of clusters, was tried and confirms up to 15%. From 10,000 units on there are fewer draws, 500 at least.

**Confirmed: `p < alpha`.** The smallest `p` is 0.0002. With two shops an arm in the held-out half there are 6 ways to draw them, so no ranking can be confirmed at 5%.

### 5.3 How far the groups' intervals can be trusted

They are less sure than they say in small arms, over few clusters, and above all where values are skewed and the arms unequal: the interval of a mean of few skewed values is too narrow on one side, and at `alpha / G` it matters most. No cheap cure was found, so notes say it: `small_segments` (under 50 units in an arm of a group), `few_clusters` (under 40), `skewed_segments` (the test that segments use).

## 6. What makes the comparison doubtful

1. *A covariate that differs between drawn arms.* It was counted after the treatment began to work, or the assignment is broken. What the treatment moved confirms a ranking although nothing varies (86% of the time in the review's example). For every column of every covariate, on all units: the gap of the arms' means over the error it has if the arms are alike, `s_u sqrt(k1/n1^2 + k0/n0^2)` with `s_u` the spread of the clusters' sums about the common mean, `t` on `K - 2`; noted when `p` times the number of columns is below 0.001.
2. *Arm sizes* that do not fit the planned shares.

Either makes the finding `unavailable` and stops the rule. The reader's other notes, such as values missing more often in one arm, come along and stop nothing, as in `analyze`.

## 7. The rule

### 7.1 Whom it treats

The units from the highest prediction down, block by block of equal ones, while the share is at most `fraction`: it stops before the first that does not fit, and says what share it reached. The cut lies halfway to the next prediction, so that the rounding of another table moves nobody. Where clusters were drawn whole ones are treated: each unit then has the mean prediction of its cluster, for the check as for the cut. New units are treated when their prediction, or their cluster's mean, is at least the cut.

### 7.2 What it says

Two effects, by 5.1 at `1 - alpha`: on those it treats, which is the choice against treating nobody, and on the others, which is what treating everybody would add. With `c` the cost of treating a unit:

| Finding | When | `predict` |
|---|---|---|
| `unavailable` | §6 | refuses |
| `treat_nobody` | nobody was the best share | nobody |
| `treat_alike` | the ranking is not confirmed, whatever the interval of the treated | refuses |
| `target` | the interval of the treated lies above `c` | the rule |
| `treat_nobody` | it lies below `c` | nobody |
| `inconclusive` | it holds `c`, or there is none, as when no block fits the share | refuses |

The first row that holds decides. Without a confirmed ranking the treated are no better a group than any other, so the effect on everybody decides, not theirs. A rule for everybody needs no ranking and skips that row. `unconfirmed=True` applies the cut whatever was found. Two tests must both pass for `target`, so neither needs a stricter level.

The others are said to gain too, to lose, or neither. *After a confirmed ranking the distance between the treated and the average runs high*, the more so the less likely the experiment was to confirm at all; for one and the same truth a smaller `p` goes with a higher number, so `p` is no guide. The print says it; the intervals still hold about as they say, except in experiments with hardly any power (§8).

### 7.3 Choosing the share

From a list of shares, and nobody. On the half to learn from: models from the other folds (§3, five or as many as an arm has clusters) predict each unit; each share is cut over that half; its net benefit is the share reached times (the effect on those treated less `c`). The largest wins, the smaller share among equals. The model is fitted again on the whole half and the rule judged once on the other half, which had no part in the choice.

## 8. Measured

By `pilot/evidence/core/code/targeting2/truth.py`; ± is one Monte Carlo error. About half of the units are held out.

**No effect on anybody, at 5%** (800 experiments each; the values lean on the covariate, up in half of them and down in the other half)

| Values | Units, share treated | Confirmed | Five groups hold together | `fit`: varies |
|---|---|---|---|---|
| normal | 400, 50% | 6.5 ± 0.9% | 95.2% | 5.5% |
| normal | 1,000, 90% | 6.1 ± 0.8% | 93.6% | 7.5% |
| lognormal | 2,000, 50% | 5.2 ± 0.8% | 96.8% | 4.0% |
| lognormal | 2,000, 90% · 10% | 5.2 · 6.6 ± 0.9% | 77.9 · 79.1 ± 1.5% | 9.8 · 7.2% |
| the same, the treated noisier | 2,000, 90% · 10% | 5.6 · 6.8 ± 0.9% | 90.0 · 94.8% | 6.0 · 5.5% |
| 95% zeros | 2,000, 90% · 10% | 4.1 · 5.5 ± 0.8% | 62.3 · 62.0 ± 1.7% | 5.5 · 7.8% |
| 3% conversion | 10,000, 90% · 10% | 6.1 · 6.6 ± 0.9% | 67.6 · 69.9 ± 1.7% | 10.0 · 6.8% |
| normal | 8 shops, 50% | 0.1% | 98.6% | 4.6% |
| normal | 20 · 40 shops, 50% | 4.4 · 4.8 ± 0.6% | 96.0 · 96.0% | 4.9 · 5.2% |
| lognormal | 20 · 40 shops, 50% | 5.1 · 4.2 ± 0.8% | 95.6 · 96.8% | not run again |
| lognormal | 40 shops, 25% | 5.1 ± 0.6% | 94.5% | 4.3% |
| 95% zeros | 40 shops, 25% | 5.4 ± 0.8% | 94.6% | not run again |
| normal | 40 shops, 10% | 4.1 ± 0.7% | 72.1 ± 1.6% | 6.4% |

**Confirmed when the effect rises by 0.3 · 0.6 · 1 per standard deviation** (noise 2; 400 experiments; ± up to 2.5)

| Units | Here | Before, by the normal approximation or the bootstrap (199 draws) |
|---|---|---|
| 1,000, 50% | 28 · 73 · 97% | 25 · 67 · 97% |
| 1,000, 90% | 9 · 32 · 68% | 16 · 41 · 76%, with too many false ones |
| 1,000 in 20 shops | 18 · 60 · 92% | 13 · 51 · 90% |
| 1,000 in 40 shops | 22 · 61 · 95% | 18 · 56 · 94% |
| 2,000 in 80 shops | 42 · 92 · 100% | 31 · 87 · 100% |

**Units that chose** (500 experiments each, about ± 1)

| Values | Units, share treated | Confirmed, no effect | Five groups hold together | Average holds |
|---|---|---|---|---|
| normal | 1,000, 50% · 2,000, 90% | 3.4 · 4.4% | 94.8 · 94.0% | 95.0 · 94.6% |
| lognormal | 2,000, 50% · 90% · 10% | 4.6 · 6.0 · 4.2% | 94.6 · 80.4 · 77.4% | 94.8 · 92.0 · 90.2% |
| 95% zeros | 4,000, 90% · 10% | 4.8 · 6.0% | 59.0 · 56.6% | 85.6 · 88.4% |
| normal | 20 · 40 shops, units choosing | 6.4 · 4.0% | 94.6 · 93.8% | 95.6 · 94.8% |
| lognormal | 40 shops, units choosing | 3.8% | 95.6% | 95.2% |
| normal · lognormal | 40 shops choosing whole | 5.4 · 4.6% | 94.2 · 88.8% | 97.8 · 93.6% |

With an effect that rises by 0.6: 77% and 39% are confirmed in the first row, 65% and 91% with units choosing in shops, 39% with whole shops.

**After a confirmed ranking** (share 0.4, 600 experiments each)

| Effect of a unit, units | Confirmed | Interval of the treated · the others holds | Gain above the average, shown · true | Finding |
|---|---|---|---|---|
| 0.2x, 2,000 | 25% | 91.5 ± 2.3 · 92.8% | 0.31 · 0.19 | target 7% |
| 0.4x, 2,000 | 61% | 95.1 · 94.6% | 0.44 · 0.39 | target 37% |
| 0.8x, 2,000 | 99% | 95.3 · 94.4% | 0.79 · 0.77 | target 94% |
| 1 + 0.4x, 2,000 | 65% | 97.7 · 95.4% | 0.45 · 0.39 | target 65% |
| -1 + 0.4x, 2,000 | 64% | 96.1 · 96.9% | 0.46 · 0.39 | treat_nobody 46%, target never |
| 0.4x, 2,000, 90% treated | 31% | 93.0 · 93.0% | 0.58 · 0.39 | target 13% |
| 0.4x, 8,000 | 99% | 94.4 · 93.9% | 0.39 · 0.39 | target 95% |
| 0.8x, x of the shop, 20 shops | 12% | 91 ± 5 · 88% | 1.73 · 0.81 | target 1% |
| 0.8x, x of the shop, 40 shops | 20% | 97 · 95% | 1.17 · 0.75 | target 6% |

In no experiment of the table was a treatment that harms those it treats called `target`.

**Seconds, a million units:** `fit` 1.9, `validate` 2.6, `rule` 2.2, choosing among three shares 3.1, units that chose 4.8, 400 clusters 1.1. A thousand: 0.05 to 0.1.

## 9. What today's package does otherwise

| Today | Here |
|---|---|
| a bootstrap and a deletion of each cluster, the wider of the two | the arms drawn again; one interval |
| a Normal approximation without clusters | the same |
| HC2 without clusters, CR1 with them; chi-square, or F | HC2 and CR2, Hotelling |
| `crc32(id)` odd is held out; a seed for the choice of a share | dealt by arm in the order of the hash, no seed |
| cuts at quantiles, so equal predictions can exceed the share | never more than the share |
| whole clusters by a share of each new batch | by the cut |
| models of the choice fitted on the other half for clusters | within the held-out half |
| `gain` without an interval | the effects on the treated and on the others, with intervals |
| `knots`, equal weights for clusters, treating the units of drawn clusters one by one, folds, draws, Qini | gone; the report has the routes |

## 10. Defects of today's package

1. A rule is `target` although it harms those it treats, costs more than it gains, or leaves out units that gain.
2. A share of 40% treats everybody when enough units have the same prediction.
3. Skewed values with unequal arms: 9 to 17% false confirmations at 5%.
4. A covariate that the treatment moved confirms a ranking, without a word.
5. A covariate that copies the arm gives every unit the same prediction but for rounding, and the check passes on it, `p = 0.0006`. Ran: `refuse.design_shape#34`, `directed.arm_as_covariate`.
6. Means of clusters that tie but for rounding are ordered by the rounding: shops a, b, d are treated and c is not. Ran: `directed.tied_store_means`.
7. `predict` applies a rule whose check failed. Ran: `four.null`.
8. At a level of 1e12 the held-out scores are formed before centring: `p = 0.00433` where exact arithmetic gives `0.00396`. Ran: `edges.offsets#50`.
9. Outcomes near 1e153 end in a model-validation error. Ran: `edges.scales`.
10. The policy's bootstrap over clusters, 999 refits, feeds no number anyone sees. Read.
11. `interact="spend"` is read letter by letter; a bootstrap's options are ignored without clusters, and said to be recorded; the array functions and the public ones refuse the same fault under different codes.
