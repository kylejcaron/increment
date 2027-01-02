# Surrogate index: the method

How `incr.surrogate` fits a prediction of a long-term outcome, how `incr.long_term` reads an experiment through it, and how `incr.surrogate.check` tests it on past experiments. The guide is [long-term effects](../../guides/long-term.md); what the method cannot show is in [limitations](../../limitations.md#surrogate-indexes). Code: `increment/surrogate/index.py` (fit, file, score), `unit.py` (the row), `past.py` and `record.py` (the check), `users.py` (other users), `increment/pool.py` and `increment/least_squares.py`.

**Notation.** A past user `i` of `n` has `p` inputs `z_i` (the short-term columns, then the index's own covariates) and a long-term outcome `y_i`. An experiment has arms `c` and `t`, of `n_c` and `n_t` users. `m_a` is arm `a`'s mean of the inputs, `z̄` the past users' mean of them, `b_0` and `b` the fitted constant and weights, and `I_a = b_0 + b·m_a` the arm's mean index. `V` is the covariance of `(b_0 + b·z̄, b)`: of the index at the past means, then of the weights.

The index `b_0 + b·z` estimates `E[y | z]` (Athey, Chetty, Imbens and Kang, arXiv 1603.09326, Definition 1) when that expectation is a straight line in `z`. A scored column is an index of one input with `b_0 = 0`, `b = 1` and `V = 0`.

## 1. The fit

Ordinary least squares of `y` on a constant and `z`. The columns are moved and scaled first, so that a column far from 0, or in cents, is judged by its spread.

With `u_ij = z_ij − z_1j`, `d_j` the mean of `u_·j`, `s_j = max_i |u_ij − d_j|` and `g = max_i |y_i − y_1|`:

```
x_ij = (u_ij − d_j) / s_j            A = [1, x]
ỹ_i  = (y_i − y_1) / g
β    = (AᵀA)⁻¹ Aᵀỹ,   W its HC2 covariance
```

A column with `s_j ≤ 1e−12 · max_i |z_ij|` is constant and becomes zeros. Columns that the ones before them already say are refused (see [cate_targeting.md](cate_targeting.md) §2.1). HC2 is as there, §2.2 (MacKinnon and White).

**The way back.** With `B` the matrix with `B_00 = g`, `B_jj = g / s_j` and `B_0j = −(z_1j + d_j) · g / s_j`, and `β` with its constant first:

```
(b_0, b) = B β + (y_1, 0, …, 0)        V = B̃ W B̃ᵀ
```

`B̃` is `B` with `B̃_0j = 0`, so that the file holds the constant's error at `z̄ = z_1 + d` and not at 0. An input far from 0 would otherwise make the lift's error the difference of two huge numbers. The constant's printed error is that at 0, `√(aᵀ V a)` with `a = (1, −z̄)`.

**Refused.** `n ≤ p + 1`; an outcome that never varies; columns that explain every value of the outcome; and a column whose weight one past user alone decides. A user with leverage `h_i ≥ 1 − 1e−8` pins a direction of the fit by itself; HC2's divisor `1 − h_i` is then 0, and its error cannot be estimated. If that direction loads a weight (not only the constant) by more than 1e−9, the column is refused.

**Tenths.** For each input, a user's middle rank is `r_i = (#{x < x_i} + #{x ≤ x_i}) / 2`, and the group is `⌊10 r_i / n⌋`. Equal values share a rank and so a group; empty groups are dropped. Each group reports its users, mean input, mean outcome and mean index. No test of straightness is made.

The fit also keeps each input's mean among past users, and the inputs' covariance.

## 2. The long-term row

The index is a weighted sum of columns, so its mean and variance in an arm follow from the arm's sums of those columns and their products. The estimate is the plain comparison of the index, the number `incr.mean` gives on a scored column:

```
D = I_t − I_c                    on the difference
L = log(I_t / I_c)               on the lift, shown as I_t / I_c − 1
```

**The weights' error.** `b` is estimated. By the delta method, with `dᵀ = m_t − m_c` and `g_b` the gradient of `L` in `(b_0, b)`:

```
Var_w(D) = dᵀ V_bb d                          V_bb: V without the constant
g_b      = (1, m_t − z̄) / I_t − (1, m_c − z̄) / I_c
Var_w(L) = g_bᵀ V g_b
```

The constant cancels in the difference and not in the lift.

**Three numbers.** Both errors, and those of a look, come from the variance that the weights give the gap `T − (1 + x) C` at a lift `x`, with `C = I_c` and `T = I_t`. With `d = (0, m_t − m_c)` and `a = (1, m_c − z̄)`, the gradient of the gap in `(b_0 + b·z̄, b)` is `d − x a`, so

```
w(x) = (d − x a)ᵀ V (d − x a) = gap + 2 · cross · x + base · x²
gap = dᵀ V d,   cross = −dᵀ V a,   base = aᵀ V a
```

(`Index.weights_variance`). At one readout `Var_w(D) = w(0) = gap`, and since `g_b = (d − x̂ a) / T` at the estimated lift `x̂ = T/C − 1`, `Var_w(L) = w(x̂) / T²`.

**Added to the users' error.** The total variance is `v_c + v_t + Var_w`, where `v_a` is the sampling variance of arm `a`. History and experiment may share users: if the history was complete before anyone was assigned, assignment is independent of it, so the arms' difference of means has mean zero given the history and is uncorrelated with the history's errors. Both sources are in the bound of Athey and others (Theorem 2).

**Reference.** Student's t. The degrees of freedom are those of the three parts by Satterthwaite's rule:

```
ν = (v_c + v_t + w)² / (v_c²/(n_c−1) + v_t²/(n_t−1) + w²/(n−p−1))        w = Var_w
```

The code applies the two-part rule twice (the arms, then the result with `w`), which is exactly this. `n − p − 1` is the history's residual degrees of freedom. It is an approximation, since HC2 errors have no exact t; the simulation measures it.

**Covariate.** With `covariate=`, `m` and `d` are adjusted by the core's shared slope (`slope` in `increment/compare.py`): `m_a − θ (x̄_a − x̄)`. The adjustment is linear in the outcome, so the adjusted difference of the index is the weighted sum of the adjusted differences of its inputs, and `g_b` uses the adjusted means.

**An arm without spread.** Whether there is an estimate, and whether a lift is withheld for it, is what `incr.mean` would say of the scored column. The weights' error widens an interval that the arms give; it does not make one. The lift is withheld where either arm's mean index is not positive, or where it is unreliable by the whole error.

**Under looks** (asymptotic method, [sequential.md](sequential.md) §2.2 and §3) the row is the index compared as a mean, and the three numbers are added to the three of its users' variance at that lift, `v(x) = V(1 + x) = (v0 + 2 v1 + v2) + 2 (v1 + v2) x + v2 x²`, where `v0`, `v1`, `v2` and `V(r)` are those of sequential.md §2.2, for the ratio `r = 1 + x`. The set is every lift with `(T − (1 + x) C)² ≤ K(N) · (v(x) + w(x))`, with `K(N)` the boundary at `N` users, unchanged. The history's error is one draw, fixed before the first user of the experiment arrived: it is the same at every look and does not shrink as users arrive, so it is added whole to the variance of each look. This is an approximation and not a proof: the boundary is that of the users' error, and the history's is taken inside it; §7 measures it. The draw is the same at every look; what it adds is `w(x)` at that look's movement of the columns. Where the change moves them, that part of the width stays as users arrive; where it moves none, the added part shrinks with the users' own. Where unequal arms are levelled, the weights' numbers come from the users kept. The index must be the same at every look; the plan's digest holds it.

**A calibrated look** (§3). The three numbers go through `Slope.applied`, and the result is multiplied by `ρ² = (t_{ν, ℓ/2} / z_{ℓ/2})²`, with `ν` the narrowest reference of §3 at today's degrees of freedom infinite, and `ℓ/2` the tail the set is cut at: `ℓ` the level the row spends, for a member of a family the family's smallest, so that the evidence that selects a row and the interval cut afterwards agree.

**Width at a look.** With `u = N/λ` at the expected `N`, the information there, the tuning solves `u − ln(1 + u) = −2 ln α`, and `K = (1 + 1/u) (ln(1 + u) − 2 ln α) = 1 + u`. At `α = 0.05`, `u = 8.212` and `K = 9.212`, against `1.960² = 3.841` for one readout: the set is `√(9.212 / 3.841) = 1.549` times as wide, for any metric with the same variance. `K(N)` is least at the expected `N`, so it is wider at every other number. At `α = 0.1` the factor is 1.68, at 0.01 it is 1.39.

**Families.** A row with a role joins what a mean of that role joins: at one readout the `secondary` family for a secondary, and with `by=` under a false-discovery rate the family of the metrics with a role. A row without a role joins none at one readout, and with `by=` under a false-discovery rate a family of long-term rows alone. Under looks a secondary joins the family of secondaries; with `by=` under Bonferroni, the default, every metric of the plan, with a role or not, is in one family, each cell at its own level, so a long-term row beside other metrics can lower their level, from the third metric on at the default rates. `segment_correction="none"` makes no family and leaves each level as it is; `"fdr"` is refused.

**Finding.** The method is `index`, or `calibrated_index` (§3). A row has a level, a side, a p-value and a finding as a mean of its role does, checked or not; a primary or a guardrail adds to a verdict the sentence that it rests on a prediction. Without a role the finding of a tested row is `reported`, with no word of "higher" or "lower". Where `by=` selects rows under a false-discovery rate, long-term rows without a role are a family of their own: they conclude nothing, so beside the other metrics they would use up rejections that no claim shows, and change what those metrics claim.

**Full detail** adds `furthest_input` and `furthest_input_shift`: the input `j` with the largest `|m_cj − mean_j| / sd_j` against the past users' mean and standard deviation, and that ratio. It also adds `inputs_shift`, the joint shift: the square root of `δᵀΣ⁻¹δ − tr(Σ⁻¹C)/n_c − p/n`, floored at zero, with `δ` the control means less the past users' means, `Σ` the past users' covariance, `C` control's covariance, `n_c` control's users, `n` the past users and `p` the number of columns. It decides nothing.

## 3. The check

Each past experiment is read once, as the sums of the outcome `y` and the inputs together, so that `y − I` can be formed, and two-sided whatever `alternative` the spec has: a gap may lie on either side. Its arm sizes are checked as `incr.analyze` checks them, and an experiment off its plan carries the note. The index is checked as fitted: errors are those of the experiment's users, not of the weights. Setting an index beside experiments that waited is the validation Zhang and others ran over 200 tests.

**The gap, per arm and per experiment** (all treatment arms added up):

```
difference   (ȳ_t − ȳ_c) − (I_t − I_c),   the effect on y − I
lift         log(ȳ_t / ȳ_c) − log(I_t / I_c)
```

For the lift, the delta method on the two ratios gives, with `u_i = y_i / ȳ_a − I_i / I_a` in arm `a`:

```
Var = s²(u_c) / n_c + s²(u_t) / n_t
```

The gap reported as a lift is `exp(gap) − 1`, the outcome's ratio over the index's. Where a mean is not positive the arm keeps its difference and says why it has no lift.

**The level** of an experiment is `r = ȳ_c / I_c − 1`, control's mean outcome over its mean index less one, with

```
Var = s²(y_i − (1 + r) I_i) / (I_c² n_c)
```

It is the error of its users alone: every experiment of a check shares the weights, so their error would move all levels together. A check of other users (below) is one sample, and its level's error holds the weights' as well.

**Over experiments**, one gap each, on each scale: the average with the Hartung and Knapp interval, the spread by DerSimonian and Laird, and Cochran's test of no spread, as the package pools segments ([heterogeneity.md](heterogeneity.md) §2 and §3; `increment/pool.py`). Uneven arms are weighted by their units, as [heterogeneity.md](heterogeneity.md) §3 says. Arms of one experiment share a control, so pooling arms would count an experiment several times. Below three experiments nothing is pooled. A spread is stated as a size only where the test rejects; otherwise the experiments differ by no more than chance explains.

**The allowance for a new experiment** (`new_gap`, from four experiments on) is where a new experiment's gap may fall. With `m` the pooled average, `h` the half-width of its interval, `t = t_{α/2, k−1}` and `S̄` the spread's mean below,

```
m ± sqrt(h² + t² · S̄)
```

on the log scale for a lift, then `exp` less one. It is an allowance, not a 95% interval: [simulated](#the-checks-of-an-index), it held a further experiment's gap 0.92 to 0.99 of the time. Where the gaps are equal to rounding, the pool takes the normal width `z/√total` with no `t` (`pool.pooled_mean`), and `S̄` is zero, so the allowance is `m ± z·se` and not a point. The allowance pools by the gaps' errors whatever the arms' sizes: the weighting by units of the pooled gap is not carried into it.

**The spread's mean** `S̄` is the mean of the spread's confidence distribution, `∫₀^∞ F_{k−1}(Q(t)) dt`, with `Q(t) = Σ r²/(v+t)`, `r` the residuals of the average and `F` the chi-square cdf (`spread_mean` in `increment/surrogate/slope.py`). With one residual per experiment and one variance `v`, it has the closed form `S̄ = E[(S/X − v)⁺]`, `S = Σ r²`, `X ~ χ²_{k−1}`. The integrand falls like `(S/t)^{(k−1)/2}`, so the integral ends only when `k − 1 > 2`: that is why four experiments are the fewest.

**The slope** (`check.slope()`, in `increment/surrogate/slope.py`) is the outcome's effect against the index's, `b`, over the arms, each arm's index effect `x` and outcome effect `y` with its errors `s_x`, `s_y`. It weights each arm by its error plus the spread between experiments: a first slope, the spread moment-estimated at it, then the slope again with the weights that spread gives. It is learned only where the index moved beyond its own error: with `d = Σ w(x² − s_x²)`, the slope is learned when `d` exceeds `z_{α/2} · √(Σ_k p_k²)`, where `p_k` is experiment `k`'s share of the error of `d`, each arm's `w · √(2 s_x⁴ + 4 max(x² − s_x², 0) s_x²)`. The same ratio `d / √(Σ_k p_k²)` is then taken with each experiment left out in turn, and must exceed 1 each time: one experiment alone does not carry the move (`one_experiment_carries_it`). Otherwise the check says why. Its error leaves one experiment out at a time, `se² = (K − 1)/K · Σ_k (b₍₋k₎ − b̄)²`, and its interval is `b ± t_{α/2, K−1} · se`. The spread of the outcome about the line, `S̄`, is the allowance's integral over the arms' residuals about the line, each weighted by one over its experiment's number of arms. On the lift, `b` is a ratio of logs, so the line takes an index lift `ℓ` to `exp(b · log(1 + ℓ)) − 1`: at an index lift of 30% and a slope of 1.5 it gives 48%, not 45%. `held(arms, alpha)`, which only the print uses, counts the arms whose outcome lies inside the interval of the slope learned without their experiment, and how many arms it could not read.

**The calibrated row** (where a slope `b` is learned and the row has an estimate on the slope's scale; `Slope.applied`). With `C`, `T` the arms' mean index, and `e` the index's own effect, `log(T/C)` or `T − C`, of variance `S²` with the users' and the weights' error:

```
e' = b e        T' = C exp(b e)   or   C + b e
H  = e² se_b² + spread²
Var(e') = b² S² + H
```

`H` has Satterthwaite's degrees of freedom of its two parts, with `K − 1` for the slope's and `max((K − 1) (spread² / (spread² + v̄))², 1)` for the spread's, `v̄` the arms' noise averaged with the fit's weights. The row's degrees of freedom are the narrowest reference (below). The three numbers of the variance of `T − (1 + x) C` are carried to `T'` as to `p T + q C`, with `p = ∂T'/∂T` and `q = ∂T'/∂C`, and `H` is added to the gap (times `T'²` on the lift); the difference and the users' own errors follow from them. `weights_df` is Satterthwaite's of the weights' part of `b² S²` and `H`. Segments share that part (section 5). The row is `beyond_checked` where `e − 2S` is above the largest index effect of a checked arm, or `e + 2S` below the smallest, 0 counting as an arm; the result then carries that note for the metric, at one readout and at a look.

**The narrowest reference** (`narrowest_df`, in `increment/numerics.py`). Satterthwaite's degrees of freedom of `b² S²` on today's `f` and `H` on its own `f_H` can fall towards 1 as `S` shrinks, and `t` then grows faster than the error falls: more users would widen the interval. An error larger than the users' own is always allowed, so with `h(d) = t_{ν(d)} · sqrt(b² S² + d + H)`, `ν(d)` Satterthwaite's of `sqrt(b² S² + d)` on `f` and `sqrt(H)` on `f_H`, the row takes, never above `f`, the `ν` at which the plain error has the half-width `min h(d)` over `d ≥ 0`. The minimum is taken over `d = H ·` (0 and 200 points from 10⁻³ to 10³, evenly apart in logs). It depends on the tail, so a row works it out at the test it is cut at. `H` leaves out `S² se_b²`, which the square of an estimated `e` holds on average already; so nothing in it moves with the number of users.

**When no number of users settles it** (`slope_cannot_settle`, for a test against 0 on a calibrated row, while a row of its metric has no finding). With no error of the users, and `H` at an index effect `x` at either end of the checked arms' reach, the half-width is `h₀ = t_ν · sqrt(H)`, `ν` the narrowest reference; at a look, `s · h₀ / z` with `s² = K(N)` at the planned number of users. With `m = b x`, a finding at one readout or on the difference takes `|m| > h`; a look on the lift tests the set `exp(m) (1 ± h)`, and takes `|exp(−m) − 1| > h`. Where neither end gives one, no change as large as the checked ones, or smaller, can. The side of a one-sided test is not looked at, so there the note can be missing. At a look the note also says whether one readout may, by `h₀`: the weights' error is not in that limit, so it is no promise.

**The tipping gap** (`tipping_gap`, in the long-term row) is how much the effect may differ before the row's interval reaches the null. Wherever the interval leaves out the null, it is taken from the shown end of the interval nearer the null: `(1 + null)/(1 + end) − 1` on the lift, `null − end` on the difference. The scale is the row's own when the null is 0, else the test's. It is empty where the interval holds the null, or no such end is shown.

**On the row.** A calibrated row (above) says that its interval allows for the past experiments' gaps for a change of about their usual size, and whether the gap depends on the index, which the slope does not mend. What follows of a verdict is for the other rows. The note of a checked index and `print(index)` give the lifts' average and spread, the tenths count below from three experiments with two tenths to compare, and the arms beyond their own error. Under a verdict of a row that is `better`, `worse`, `no_worse`, `higher` or `lower`, the allowance is set beside the tipping gap `g`: it is enough to flip the finding where its lower end lies below `g < 0`, or its upper end above `g > 0`. The allowance is of average gaps, which can cancel across tenths. So where `u` of `m` experiments are uneven and `P(X ≥ u) < α` for `X` binomial `(m, α)`, a range that would not flip the finding says that the gap depends on the index. Short of that, with fewer than three experiments to compare by tenths, it says that too few can show whether the gap depends on it. The tail already allows for how few experiments there are, so it has no minimum of its own: 2 uneven of 2 counts, though the row's note gives counts from three.

**Arms beyond their own error.** The share of arms with a lift gap for which `|gap| > z_{1−α/2} · se`, on the difference where no arm has a lift. The print, `print(index)` and the note of a checked index give the count, from one experiment on. About `α` of them should be, on average; arms of one experiment share a control, so the share varies more than for separate experiments. It needs no pooling.

**Calls.** For each arm, the outcome's own test and the test the row of §2 would have, two-sided, weights' error included: `higher`, `lower` or `inconclusive` at `α`, on the lift where both have one and else on the difference. The check prints the 3×3 table; the share that agree; the share that would agree by chance, `Σ_c p_c q_c` over the three calls, with `p` the outcome's shares and `q` the index's; and with `better=`, the precision and recall of the call to launch. A wrong weight shows only where the index's columns move; the print says in how many arms the index itself is seen to.

**An arm or experiment without an estimate** (too few users, or none) keeps its reason and is left out of the average, the share and the calls. An arm without one is not added into its experiment's gap.

**The same index.** `+` and `with_check` require the same outcome and columns, and the same constant and weights to nine digits (`math.isclose`, `rel_tol=1e-9`, `abs_tol=1e-12`); otherwise `conflicting_option`. The outcome counts because every scored column has constant 0 and weight 1. `+` also wants the same `alpha` and `better`, and no experiment named twice.

### By tenths of the index

Each experiment is read a second time, with each user's tenth of the index as a segment. The users are those the experiment counts: control and every treatment arm with an estimate, with a value in the outcome and in each column. A tenth is the user's middle rank over all of them, arms together, as in §1: `⌊10 r_i / n⌋`. So equal values share a tenth, and there may be fewer than ten.

What is ranked is `round(i / max|i| · 10⁹)`, with `i` the user's index. A table in memory and a warehouse add the same terms in another order and can differ in the last digits. The key rounds to billionths of the largest, so such totals share a rank and both ways in form the same tenths, but for a total that happens to lie on a rounding edge.

`tenth` runs from 0, the lowest index, to 9. In tenth `k`, `control_gap` is `c_k`, control's mean outcome less its mean index, and `gap` is `g_k`, the effect on `y − I` with the treatment arms added up, with the error of its users alone. `index` is the mean index of all the tenth's users. Both sums below take a tenth only with an error and 50 users or more in each arm: a variance estimated on fewer is too poor to weigh by. Under a valid index the share of uneven experiments was up to 0.072 with 20 users in each arm and up to 0.058 with 50 ([simulation](#the-checks-of-an-index)). A tenth left out keeps its own gap, error and reason.

- **Where they add up.** Wherever every tenth with users has both arms, the experiment's gap is `Σ_k (n_tk / n_t)(g_k + c_k) − Σ_k (n_ck / n_c) c_k`. It is not an average of the `g_k` alone, since a change can move users between tenths.
- **Uneven** (`uneven`). Cochran's test of one gap across the tenths, per experiment (`pool.spread_of`), counted over the experiments with two tenths or more.
- **A bend cancels.** Where the outcome is no line in the columns, `y − I` has a mean that depends on the index. Users of both arms in a tenth have about the same index, so they share that mean, and `g_k` loses it. `c_k` shows it.

Tenths are formed after the change. A tenth's gap compares users at the same index in two arms, not the same users.

### The joint shift

Each experiment's `shift` is `inputs_shift` of its control users (§2). It is empty for a scored column and for fewer than two control users.

## 4. Other users whose outcome is known

The users are a table `u` with the outcome and the index's columns. Index `i = c + w·x` as fitted.
As many users as it was fitted on, whose weights fitted again predict what the index does to nine
digits, are the fitted ones: named as such, with no level.

- Level: `r = mean(y) / mean(i) - 1`. Its error is `sqrt(v + (1+r)² a'Va) / mean(i)`, where
  `v = var(y - (1+r) i) / n` and `a = (1, mean(x) - index means)`, `V` the index's covariance.
  A mean index of zero or below gives no level.
- Change of a weight: `again - own`; its error `sqrt(var_again + var_index)`, each variance with
  the constant taken at zero of the columns, as the index holds them.
- A refit the users cannot support (a column the same for all of them, within rounding as the
  index judges it, collinear columns, a weight one user decides, a constant outcome) leaves every
  weight with no change and the reason `refit_refused`. Too few users are refused.
- Tenths: the index's, by the rank of §3.

## 5. What segments and summaries answer

**Segments.** All rows of one metric share the weights' error, and calibrated rows the past experiments'. The test, the spread and `contrast` of `incr.heterogeneity` leave the shared error out, as it cancels where segments move the same inputs; [limitations](../../limitations.md) say what that costs where they do not. The slope's error does not cancel: the difference of two calibrated segments is the slope times the difference of their index effects. So the p-value of a calibrated test is the larger of Cochran's and the two-sided t test of `b / se_b` on `K − 1` against 0, and `contrast` adds `|difference| · se_b / |b|` to the users' error, with the narrowest reference (§3) of the two. A segment with no effect on the slope's scale, such as one whose index mean is not above 0, stays uncalibrated: beside calibrated ones it is left out of every comparison, on both scales, with the reason that its own row gives. A pooled effect, the shrunken effects and a roll-out hold the shared error ([heterogeneity.md](heterogeneity.md) §3, §4 and §6). How often the 95% interval of the pooled lift held the true one, with four segments of one true effect, before that error was added and after:

| Experiment | Past users | Before | After | Width, before and after (points of lift) |
|---|---|---|---|---|
| Usual effect, 20,000 users | 500 | 0.946 | 0.960 | 3.42, 3.52 |
| | 2,000 | 0.948 | 0.953 | 3.41, 3.44 |
| | 5,000 | 0.947 | 0.950 | 3.42, 3.42 |
| Large effect, 40,000 users | 500 | 0.632 | 0.966 | 0.78, 1.72 |
| | 2,000 | 0.836 | 0.969 | 0.78, 1.09 |
| | 5,000 | 0.901 | 0.970 | 0.77, 0.91 |
| The same, segments that move different inputs | 500 | 0.847 | 0.996 | 1.07, 1.87 |
| | 2,000 | 0.914 | 0.993 | 0.87, 1.15 |
| | 5,000 | 0.939 | 0.986 | 0.81, 0.94 |

Since then the two parts are joined by one reference, and the width stayed within 0.1%: both formulas were worked out on the same 3,000 drawn sets of estimates, for 3, 4 and 10 segments, a shared error of 0.3, 1 and 3 times a pooled own one, and 500 and 5,000 past users.

One standard error is at most 0.007. The usual effect is the one of §7; the large one is a difference of 0.6 in an outcome whose noise around the index is 6. The error matters where the experiment is large beside the history and the change moves the inputs far. Seed 0, 5,000 runs a row, at commits `ef2ea2799` and `2b2bc7ef2`, by [simulate_pooled_segments.py](https://github.com/kylejcaron/increment/blob/48d14d2e10ea526c7ee32ca8e4b092e066a9e141/scripts/simulate_pooled_segments.py).

**A result's full-detail frame** holds the error of the users alone, `users_diff_se` and `users_log_lift_se`, and `weights_df` where the weights or past experiments add error, and on a calibrated row `slope`, `slope_se` and `slope_df`; `incr.heterogeneity` on it reads them and answers as on the result. A table without the columns gets `shared_error_unknown` on a long-term row, since it does not say how much error its rows share; `weights_error_left_out` is given where rows are compared by less than their whole error. Experiments of a table are compared and pooled by their whole errors, since they may come from separate indexes.

**Summaries.** A summary holds the sums of the columns of the index, not its weights, so it answers any index over the same columns, covariate and `missing=`. `incr.Summary.from_stats` holds one column and cannot.

## 6. Not in the interval

- How far the four conditions are from true: the change reaching the outcome only through the inputs, the weights being what moving a column does, the outcome being a line in them, and the experiment's users being like the past ones. A verdict on the row, at one readout or at a look, rests on them too.
- The error of a model that scored a column, for a scored index.
- What a check found, but for its slope: the gaps, their spread and the allowance move and widen no row, except that a calibrated row's interval takes in the slope's error and the spread of past experiments about it (section 3).

## 7. Simulation

A simulation draws worlds where the true effect is known, and counts how often each 95% interval holds it. `±` is one standard error of the simulation. Seed 0, run at commit `eb1007e08`; the larger run of the false alarms is seed 1000 with 20,000 runs. The script is [simulate_long_term.py at a30927fff](https://github.com/kylejcaron/increment/blob/a30927fffee4f82f41deba1673d2fa527739cad8/scripts/simulate_long_term.py).

### Coverage of the long-term effect

Users per experiment: Normal inputs 16,000 (24,000 over three arms), skewed and zero-heavy spend 200,000, yes/no and revenue outcomes 100,000. In the settings below the four conditions hold. Width is the row's half-width over that of waiting (lift). Numbers in brackets are past users.

| Setting | Lift covered | Difference covered | Width over waiting's |
|---|---|---|---|
| Normal inputs [500] | 0.955 ±0.010 | 0.963 ±0.010 | 0.78 |
| Normal inputs [5,000] | 0.956 ±0.005 | 0.956 ±0.005 | 0.75 |
| Normal inputs [200,000] | 0.954 ±0.005 | 0.954 ±0.005 | 0.75 |
| Skewed spend, 30% buy [500] | 0.882 ±0.016 | 0.863 ±0.017 | 0.98 |
| Skewed spend, 30% buy [5,000] | 0.915 ±0.014 | 0.915 ±0.014 | 0.96 |
| Skewed spend, 30% buy [200,000] | 0.930 ±0.013 | 0.930 ±0.013 | 0.85 |
| Zero-heavy spend, 10% buy [500] | 0.905 ±0.015 | 0.875 ±0.017 | 0.88 |
| Zero-heavy spend, 10% buy [5,000] | 0.920 ±0.014 | 0.882 ±0.016 | 0.88 |
| Zero-heavy spend, 10% buy [200,000] | 0.940 ±0.012 | 0.943 ±0.012 | 0.87 |
| Normal, adjusted for the covariate [5,000] | 0.953 ±0.005 | 0.952 ±0.005 | 0.65 |
| Three arms, the first treatment arm [5,000] | 0.950 ±0.005 | 0.951 ±0.005 | 0.75 |
| Three arms, the second treatment arm [5,000] | 0.955 ±0.005 | 0.953 ±0.005 | 0.76 |
| Past users also in the experiment, 31% of it [5,000] | 0.953 ±0.005 | 0.955 ±0.005 | 0.75 |

With 5,000 past users or more and Normal inputs, the row holds 95 of 100, adjusted or not, with three arms, and with past users also in the experiment. With skewed or zero-heavy spend and 500 to 5,000 past users it covered 0.86 to 0.92: skew asks for more past users.

In the next table the straight line is only an approximation, or wrong. All use 200,000 past users. "Index over truth" is the index's effect divided by the true one.

| Setting | Lift covered | Difference covered | Width over waiting's | Index over truth |
|---|---|---|---|---|
| Yes/no outcome, more buyers, index on spend and bought | 0.970 ±0.009 | 0.973 ±0.008 | 0.54 | 0.991 ±0.007 |
| Yes/no outcome, larger baskets, index on spend and bought | 0.835 ±0.019 | 0.833 ±0.019 | 0.53 | 0.541 ±0.024 |
| Revenue, more buyers, index on spend | 0.015 ±0.006 | 0.005 ±0.004 | 0.43 | 0.501 ±0.006 |
| Revenue, more buyers, index on spend and bought | 0.975 ±0.008 | 0.973 ±0.008 | 0.54 | 1.013 ±0.007 |
| Revenue, larger baskets, index on spend | 0.800 ±0.020 | 0.800 ±0.020 | 0.45 | 1.498 ±0.022 |
| Revenue, larger baskets, index on spend and bought | 0.930 ±0.013 | 0.930 ±0.013 | 0.54 | 0.781 ±0.027 |

A line through spend alone misses revenue that has a step and a curve. A 0/1 column mends the change that makes more people buy, and not the one that makes baskets larger.

### False alarms with no effect

How often the 95% interval excludes zero when treatment does nothing. A right interval does so 5 times in 100.

| Index | Users | Lift interval excludes 0 | Difference interval excludes 0 |
|---|---|---|---|
| Valid, 20,000 past users | 16,000 | 0.064 ±0.005 | 0.064 ±0.005 |
| Valid, 20,000 past users | 160,000 | 0.051 ±0.005 | 0.051 ±0.005 |
| Confounded, 20,000 past users | 16,000 | 0.050 ±0.005 | 0.050 ±0.005 |
| Confounded, 20,000 past users | 160,000 | 0.051 ±0.005 | 0.051 ±0.005 |
| Bent (a line through zero-heavy revenue), 200,000 past users | 16,000 | 0.049 ±0.005 | 0.048 ±0.005 |
| Bent (a line through zero-heavy revenue), 200,000 past users | 160,000 | 0.051 ±0.005 | 0.050 ±0.005 |

The false alarms stay near 0.05 even for a confounded or a bent index: an index moves only where treatment moves its columns. The row for the valid index with 16,000 users gave 0.064; the same row with another seed and 20,000 runs gave 0.048 ±0.002.

### What a check shows

With 200,000 past users and past experiments of 16,000 users each. `New` is the coverage of the row in a new experiment of the same world. The other columns are how often the check showed something, or the shares it printed. "No spread rejected" is how often the test that all experiments have the same gap said otherwise. A valid world has it, and "Average gap excludes 0", at 0.05.

The worlds: the index is **valid**; its weights are **confounded** and past effects go one way, or both ways; a change also moves the outcome **directly** (by 0.10 on average, or by 0 on average with a spread); the weights are confounded and **70%** of experiments leave the confounded column alone; an amount added to everyone puts them at a **level** 30% above the history's (control's mean is 10.4, not 8, in those rows).

| World | Past | New: lift | New: difference | Average gap excludes 0 | No spread rejected | Arms beyond error | Calls agree | By chance |
|---|---|---|---|---|---|---|---|---|
| Valid | 3 |  |  | 0.035 ±0.009 | 0.075 ±0.013 | 0.062 ±0.007 | 0.927 ±0.008 | 0.863 ±0.010 |
| Valid | 12 | 0.956 ±0.005 | 0.956 ±0.005 | 0.045 ±0.005 | 0.051 ±0.005 | 0.050 ±0.001 | 0.917 ±0.002 | 0.822 ±0.003 |
| Confounded, one way | 3 |  |  | 0.253 ±0.022 | 0.180 ±0.019 | 0.425 ±0.014 | 0.813 ±0.011 | 0.743 ±0.012 |
| Confounded, one way | 12 | 0.703 ±0.010 | 0.695 ±0.010 | 0.985 ±0.003 | 0.373 ±0.011 | 0.424 ±0.003 | 0.843 ±0.002 | 0.739 ±0.003 |
| Confounded, both ways | 3 |  |  | 0.062 ±0.012 | 0.675 ±0.023 | 0.472 ±0.014 | 0.831 ±0.010 | 0.510 ±0.009 |
| Confounded, both ways | 12 | 0.634 ±0.011 | 0.636 ±0.011 | 0.048 ±0.005 | 0.997 ±0.001 | 0.480 ±0.003 | 0.816 ±0.002 | 0.373 ±0.001 |
| Direct, mean 0.10 | 3 |  |  | 0.145 ±0.018 | 0.600 ±0.025 | 0.552 ±0.014 | 0.923 ±0.007 | 0.892 ±0.009 |
| Direct, mean 0.10 | 12 | 0.473 ±0.011 | 0.464 ±0.011 | 0.797 ±0.009 | 0.984 ±0.003 | 0.556 ±0.003 | 0.924 ±0.002 | 0.875 ±0.002 |
| Direct, mean 0 | 3 |  |  | 0.058 ±0.012 | 0.565 ±0.025 | 0.389 ±0.014 | 0.831 ±0.011 | 0.783 ±0.011 |
| Direct, mean 0 | 12 | 0.656 ±0.011 | 0.650 ±0.011 | 0.054 ±0.005 | 0.975 ±0.004 | 0.390 ±0.003 | 0.835 ±0.002 | 0.768 ±0.003 |
| Confounded, 70% still | 3 |  |  | 0.030 ±0.009 | 0.340 ±0.024 | 0.223 ±0.012 | 0.887 ±0.009 | 0.638 ±0.009 |
| Confounded, 70% still | 12 | 0.833 ±0.019 | 0.828 ±0.019 | 0.195 ±0.020 | 0.760 ±0.021 | 0.217 ±0.006 | 0.880 ±0.005 | 0.552 ±0.004 |
| Level 30% above | 3 |  |  | 0.330 ±0.024 | 0.085 ±0.014 | 0.363 ±0.014 | 0.915 ±0.008 | 0.848 ±0.010 |
| Level 30% above | 12 | 0.725 ±0.022 | 0.950 ±0.011 | 0.993 ±0.004 | 0.170 ±0.019 | 0.380 ±0.007 | 0.923 ±0.004 | 0.826 ±0.006 |
| Valid | 30 |  |  | 0.050 ±0.011 | 0.040 ±0.010 | 0.050 ±0.002 | 0.923 ±0.002 | 0.822 ±0.004 |
| Valid | 100 |  |  | 0.052 ±0.011 | 0.055 ±0.011 | 0.050 ±0.001 | 0.922 ±0.001 | 0.820 ±0.002 |
| Confounded, one way | 30 |  |  | 1.000 ±0.000 | 0.642 ±0.024 | 0.424 ±0.005 | 0.838 ±0.004 | 0.735 ±0.004 |
| Confounded, one way | 100 |  |  | 1.000 ±0.000 | 0.985 ±0.006 | 0.419 ±0.002 | 0.841 ±0.002 | 0.725 ±0.002 |
| Confounded, both ways | 30 |  |  | 0.052 ±0.011 | 1.000 ±0.000 | 0.475 ±0.005 | 0.816 ±0.004 | 0.351 ±0.002 |
| Confounded, both ways | 100 |  |  | 0.050 ±0.011 | 1.000 ±0.000 | 0.478 ±0.002 | 0.813 ±0.002 | 0.338 ±0.001 |
| Direct, mean 0.10 | 30 |  |  | 0.993 ±0.004 | 1.000 ±0.000 | 0.559 ±0.005 | 0.926 ±0.002 | 0.879 ±0.003 |
| Direct, mean 0.10 | 100 |  |  | 1.000 ±0.000 | 1.000 ±0.000 | 0.555 ±0.002 | 0.924 ±0.001 | 0.874 ±0.002 |
| Direct, mean 0 | 30 |  |  | 0.043 ±0.010 | 1.000 ±0.000 | 0.393 ±0.004 | 0.837 ±0.003 | 0.767 ±0.004 |
| Direct, mean 0 | 100 |  |  | 0.045 ±0.010 | 1.000 ±0.000 | 0.395 ±0.002 | 0.837 ±0.002 | 0.766 ±0.002 |
| Confounded, 70% still | 30 |  |  | 0.637 ±0.024 | 0.965 ±0.009 | 0.220 ±0.004 | 0.879 ±0.003 | 0.539 ±0.002 |
| Confounded, 70% still | 100 |  |  | 0.998 ±0.003 | 1.000 ±0.000 | 0.218 ±0.002 | 0.880 ±0.002 | 0.533 ±0.001 |
| Level 30% above | 30 |  |  | 1.000 ±0.000 | 0.280 ±0.022 | 0.388 ±0.004 | 0.924 ±0.002 | 0.825 ±0.004 |
| Level 30% above | 100 |  |  | 1.000 ±0.000 | 0.620 ±0.024 | 0.387 ±0.002 | 0.922 ±0.001 | 0.821 ±0.002 |

- **Three experiments show little.** In the failing worlds either the average gap or the spread was seen in 37% to 74% of checks. A quiet check of three experiments is weak evidence.
- **Twelve show most failures.** Either signal was seen in 79% of checks or more.
- **Direct effects that average 0** do not move the average; the spread shows them.
- **Read the share of arms beyond their own error.** It is near 0.05 for a valid index with many past users for the size of the experiments, and far above it in the failing worlds. With 500 past users and experiments of 200,000 it was 0.22 for a valid one. With few arms, one beyond its error proves little.
- **Agreement misleads.** In the world with direct effects of 0.10, calls agree in 92% of arms and the row covers 0.47.
- **An amount added to everyone moves the lift and not the difference**: the lift is held 0.73 of the time, the difference 0.95.

### The checks of an index

Seed 0, run at commit `94bad4600`, with [simulate_index_checks.py](https://github.com/kylejcaron/increment/blob/94bad460025d020b0d4d164be9094ced2f02c51b/scripts/simulate_index_checks.py). Where nothing is wrong, the share of intervals that leave out zero should be 0.05. `python -m validation surrogate_checks` measures the figures of the guide again.

**Tenths.** Twelve past experiments a check, 50,000 past users unless said. "Uneven" is the share of experiments whose tenths differ. 5,000 checks in the first seven rows, 1,000 in the others.

| Index valid, unless the row says | Users per experiment | Uneven |
|---|---|---|
| Normal columns, half treated | 20,000 | 0.052 ±0.001 |
| Normal columns, 1 in 10 treated | 20,000 | 0.052 ±0.001 |
| Zero-heavy spend, half treated | 20,000 | 0.050 ±0.001 |
| Zero-heavy spend, 1 in 10 treated | 20,000 | 0.053 ±0.001 |
| Normal columns, 1 in 10 treated | 5,000 | 0.056 ±0.001 |
| Zero-heavy spend, half treated | 2,000 | 0.054 ±0.001 |
| Zero-heavy spend, 1 in 10 treated | 5,000 | 0.056 ±0.001 |
| Normal columns, 5,000 past users | 20,000 | 0.052 ±0.002 |
| The same gap of 0.1 in every tenth | 20,000 | 0.045 ±0.002 |
| A bend in the outcome, both arms alike | 20,000 | 0.054 ±0.002 |
| A gap that falls with the index and cancels on average, a scored column | 20,000 | 1.000 ±0.000 |

Small, unequal experiments stay a little above 0.05. In a separate run of 8,400 experiments a case, with tenths taken from 20 users in each arm, their uneven share reached 0.072, and from 50 at most 0.058, which is why a tenth needs 50. A gap that is the same in every tenth is for the average to show, and a bend that both arms share cancels.

**Other users.** An index fitted on 2,500 users and checked on 2,500 alike, 5,000 times: the level's interval left out zero in 0.045 ±0.003 with Normal columns, and the weights' intervals in 0.044 to 0.054 with Normal columns, the guide's shop or lognormal spend, but for the weight of lognormal spend, 0.066 ±0.004. The numbers of one check move together: two or more of its four weights, the constant included, left out zero in 0.068 ±0.006 of checks for shop users, as `python -m validation surrogate_checks` measures.

**The allowance for a new experiment.** How often it held the gap of a further experiment, 5,000 runs a cell, a simulation error of 0.001 to 0.004. Columns are the spread between experiments over the error of one; the first number is for past experiments of one size, the second for sizes from 800 to 80,000 users.

| Past experiments | No spread | Half | One | Three |
|---|---|---|---|---|
| 4 | 0.992 / 0.995 | 0.985 / 0.994 | 0.980 / 0.990 | 0.981 / 0.981 |
| 12 | 0.988 / 0.991 | 0.949 / 0.960 | 0.939 / 0.942 | 0.960 / 0.956 |
| 30 | 0.994 / 0.992 | 0.920 / 0.934 | 0.933 / 0.944 | 0.957 / 0.954 |
| 100 |  | 0.918 / 0.921 |  |  |

It held 0.98 or more with four past experiments, or where the experiments do not differ, and 0.92 to 0.96 otherwise, least with many past experiments that differ by about half their own error.

**The slope's interval.** Histories with a true slope of 0, 0.5 or 1, index effects spread over 2 or 4 times an error of 0.010, and outcomes that lie off the line by 0, 1 or 3 times theirs, each drawn at random, and none kept for its result; 5,000 of each length, by `python -m validation surrogate_checks`. In the last column the experiments' own errors are up to ten times as large, and the effects and distances stay as they are.

| Past experiments | Learned a slope | Its 0.95 interval held the true slope | The same, errors up to tenfold apart |
|---|---|---|---|
| 4 | 50% | 93% | 91% |
| 6 | 71% | 94% | 89% |
| 12 | 93% | 94% | 93% |
| 30 | 100% | 95% | 95% |

So the interval is a little short of what it is made for, and most so with few experiments of very different size.

**The shift of alike users.** The 95th percentile of `inputs_shift` in 1,000 runs, where the experiment's users are like the past ones.

| Columns | Control users | Normal | Zero-heavy |
|---|---|---|---|
| 3 | 1,000 | 0.072 | 0.061 |
| 3 | 4,000 | 0.036 | 0.036 |
| 3 | 100,000 | 0.012 | 0.013 |
| 14 | 1,000 | 0.100 | 0.103 |
| 14 | 4,000 | 0.049 | 0.054 |
| 14 | 100,000 | 0.017 | 0.018 |

### A valid index with a small history

Twelve past experiments, all with a valid index.

| Past users | Each experiment | New: lift | New: difference | Average gap excludes 0 | No spread rejected | Arms beyond error | Calls agree | By chance |
|---|---|---|---|---|---|---|---|---|
| 500 | 20,000 | 0.968 ±0.009 | 0.968 ±0.009 | 0.172 ±0.019 | 0.068 ±0.013 | 0.072 ±0.004 | 0.940 ±0.003 | 0.866 ±0.005 |
| 500 | 200,000 | 0.960 ±0.010 | 0.958 ±0.010 | 0.593 ±0.025 | 0.158 ±0.018 | 0.215 ±0.011 | 0.998 ±0.001 | 0.983 ±0.003 |
| 5,000 | 20,000 | 0.975 ±0.008 | 0.973 ±0.008 | 0.052 ±0.011 | 0.060 ±0.012 | 0.053 ±0.003 | 0.938 ±0.003 | 0.868 ±0.005 |
| 5,000 | 200,000 | 0.978 ±0.007 | 0.970 ±0.009 | 0.172 ±0.019 | 0.043 ±0.010 | 0.070 ±0.004 | 0.997 ±0.001 | 0.984 ±0.002 |
| 50,000 | 20,000 | 0.975 ±0.008 | 0.975 ±0.008 | 0.033 ±0.009 | 0.058 ±0.012 | 0.055 ±0.003 | 0.937 ±0.003 | 0.869 ±0.005 |
| 50,000 | 200,000 | 0.978 ±0.007 | 0.978 ±0.007 | 0.070 ±0.013 | 0.030 ±0.009 | 0.048 ±0.003 | 0.997 ±0.001 | 0.984 ±0.002 |

A valid index can fail a check because its fitted weights are off: the check reads that as a gap. It checks clean from 50,000 past users with experiments of 200,000, and from 5,000 with experiments of 20,000. With 500, the larger the experiments, the more often the average gap excludes 0.

### At every look

Seed 0 at commit `8d20187fb`, 56,000 runs, by [simulate_long_term_looks.py](https://github.com/kylejcaron/increment/blob/8d20187fb12129b2f8b545ea9f24aa248b9f181a/scripts/simulate_long_term_looks.py).

**Fixed before the run.** The cells, and what counts in each run: the true lift outside the row's interval at any look; a long-term primary saying `better` at any look with no true effect; a long-term guardrail clearing its 2% margin at any look when the true loss is exactly 2%. The bar is 0.05 plus three standard errors at 0.05 (0.0707 with 1,000 runs, 0.0792 with 500), for every cell with Normal inputs and for skewed inputs with 5,000 past users or more. Trial runs of the script at 2% of the runs used the same seed, so they were the first runs of each cell; the bars were fixed before any run. A cell over its bar by less than two further standard errors was to be run again at seed 1000 with four times the runs, and one further over failed at once; none was over.

**Worlds.** Arms are equal and drawn at random. *Normal*: the outcome is linear in two inputs and a covariate, with Normal noise. *Skewed*: 30% of users buy, spend is Gamma(2, 25), a second input is a number of visits, drawn as a Normal value around 10, and the noise grows with spend. *none*: no change. *main*: the change moves the first input (by 0.08, or one more buyer in 100). *side*: it moves the second input, which has the smaller weight, by 0.4 of its spread. *loss main* and *loss side*: a true loss of 2% through the one or the other. The conditions of §2 hold in all of them. A `*` marks a cell with no bar.

#### The true lift outside the interval at any look

16,000 users, five looks (24 cells, 1,000 runs each):

| World, inputs | 500 past | 2,000 past | 5,000 past | 50,000 past |
|---|---|---|---|---|
| none, normal | 0.005 | 0.006 | 0.010 | 0.009 |
| none, skewed | 0.001* | 0.011* | 0.004 | 0.006 |
| main, normal | 0.009 | 0.007 | 0.006 | 0.009 |
| main, skewed | 0.004* | 0.007* | 0.004 | 0.007 |
| side, normal | 0.008 | 0.006 | 0.011 | 0.010 |
| side, skewed | 0.003* | 0.003* | 0.007 | 0.007 |

100,000 users, five looks (16 cells, 500 runs each):

| World, inputs | 500 past | 2,000 past | 5,000 past | 50,000 past |
|---|---|---|---|---|
| none, normal | 0.000 | 0.010 | 0.008 | 0.008 |
| none, skewed | 0.006* | 0.002* | 0.016 | 0.010 |
| side, normal | 0.006 | 0.002 | 0.004 | 0.008 |
| side, skewed | 0.002* | 0.002* | 0.004 | 0.012 |

15 looks out to 48,000 users, with 16,000 expected (8 cells, 500 runs each):

| World, inputs | 500 past | 5,000 past |
|---|---|---|
| none, normal | 0.008 | 0.016 |
| none, skewed | 0.006* | 0.012 |
| side, normal | 0.014 | 0.014 |
| side, skewed | 0.006* | 0.006 |

Every cell is between 0.000 and 0.016, far under the 0.05 that is promised, and no cell with a bar is near it. The row is conservative here. That is what to expect of an interval that must hold at every number of users, however often it is read: at five or fifteen looks only a few of those chances to miss are taken, and at the planned number of users the interval is already 1.549 times one readout's (§2). No interval was missing and no row had a reason in any of these 48 cells.

#### The verdicts

With no true effect, the long-term primary said `better` at some look in 0.000 to 0.008 of runs (cells of *none*: at most 0.005 with 16,000 users, 0.008 with 100,000, 0.008 at 15 looks). At a true loss of exactly the margin, the guardrail cleared it in:

16,000 users, five looks (16 cells, 1,000 runs each):

| World, inputs | 500 past | 2,000 past | 5,000 past | 50,000 past |
|---|---|---|---|---|
| loss main, normal | 0.006 | 0.004 | 0.010 | 0.004 |
| loss main, skewed | 0.006* | 0.011* | 0.010 | 0.009 |
| loss side, normal | 0.007 | 0.001 | 0.008 | 0.009 |
| loss side, skewed | 0.009* | 0.006* | 0.005 | 0.010 |

That is 0.001 to 0.011.

#### What the weights' error adds

The half-width of the row over that of the scored column, at the last look, 16,000 users (the median over the first 50 runs of each cell):

| World, inputs | 500 past | 2,000 past | 5,000 past | 50,000 past |
|---|---|---|---|---|
| none, normal | 1.00 | 1.00 | 1.00 | 1.00 |
| none, skewed | 1.01 | 1.00 | 1.00 | 1.00 |
| main, normal | 1.02 | 1.01 | 1.00 | 1.00 |
| main, skewed | 1.02 | 1.00 | 1.00 | 1.00 |
| side, normal | 1.43 | 1.13 | 1.05 | 1.01 |
| side, skewed | 1.46 | 1.13 | 1.05 | 1.01 |

With few past users the added width is large where a change moves the weakly weighted input a long way (up to 1.46), and next to nothing where it moves the main one (1.00 to 1.02).

Leaving the error out is not safe. In the *side*, Normal world with 500 past users and 100,000 users, the scored column read at the same five looks had the true lift outside its interval in 0.287 ±0.014 of 1,000 runs, against the row's 0.006 (the script run with `--selftest --seed 7 --runs-scale 5`). A plain one-readout interval of the row itself, read at five looks with no true effect, 500 past users and 16,000 users, missed in 0.131 ±0.011.

#### A change that also acts outside the inputs (no bar)

The shop of the guide: the index is fitted on 14-day spend, purchases and a covariate. In *hidden-primary* one more user in 100 buys and repeat revenue falls by 10%; in *hidden-guardrail* repeat revenue falls by 10% alone. The true lifts, in closed form, are -1.18% and -3.18%. The long-term row is read as a primary and as a guardrail with a 2% margin.

| World | Past users | Users | True lift | Primary `better`, one readout | Guardrail clears, one readout | Primary `better`, any of five looks | Guardrail clears, any of five looks |
|---|---|---|---|---|---|---|---|
| hidden-primary | 5,000 | 16,000 | -1.18% | 0.268 ±0.020 | 0.866 ±0.015 | 0.074 ±0.012 | 0.536 ±0.022 |
| hidden-primary | 50,000 | 16,000 | -1.18% | 0.282 ±0.020 | 0.848 ±0.016 | 0.094 ±0.013 | 0.518 ±0.022 |
| hidden-guardrail | 5,000 | 16,000 | -3.18% | 0.036 ±0.008 | 0.336 ±0.021 | 0.006 ±0.003 | 0.110 ±0.014 |
| hidden-guardrail | 50,000 | 16,000 | -3.18% | 0.022 ±0.007 | 0.348 ±0.021 | 0.002 ±0.002 | 0.098 ±0.013 |
| hidden-primary | 5,000 | 100,000 | -1.18% | 0.936 ±0.011 | 1.000 ±0.010 | 0.718 ±0.020 | 1.000 ±0.010 |
| hidden-primary | 50,000 | 100,000 | -1.18% | 0.936 ±0.011 | 1.000 ±0.010 | 0.684 ±0.021 | 1.000 ±0.010 |
| hidden-guardrail | 5,000 | 100,000 | -3.18% | 0.018 ±0.006 | 0.936 ±0.011 | 0.004 ±0.003 | 0.678 ±0.021 |
| hidden-guardrail | 50,000 | 100,000 | -3.18% | 0.030 ±0.008 | 0.938 ±0.011 | 0.002 ±0.002 | 0.752 ±0.019 |

Where every run agrees, the `±` shown is the error at a rate of 0.05.

In *hidden-primary* the true loss is inside the margin, so a guardrail that clears is right; what misleads is a primary that says `better`: 0.268 and 0.282 of experiments of 16,000 users and 0.936 of 100,000 at one readout, and 0.074 to 0.094 and 0.684 to 0.718 at any of five looks. In *hidden-guardrail* the true loss is beyond the margin, and the guardrail cleared it in 0.336 to 0.348 at 16,000 users and 0.936 to 0.938 at 100,000 at one readout (0.098 to 0.110 and 0.678 to 0.752 at looks). More users make the wrong verdict more certain, not less.

### The calibrated row

How often the 95% interval of a row calibrated by a slope (section 3) holds the true long-term effect. Every past experiment and the new one have 16,000 users unless said otherwise, and the index is fitted on 5,000 past users. A change of the usual size is drawn as the past ones were. One readout was drawn 14,000 times for a right index, 3,000 for the experiments kept because they won, 1,000 for the unlike changes and about 5,000 for the rest; the looks 3,000 times. Seed 0; one standard error is at most 0.01 but in the table of unlike changes, where it is 0.02. Scripts: [one readout](https://github.com/kylejcaron/increment/blob/ef3d8d50a44243aac91242508a3faede19f33d92/scripts/simulate_calibration.py), [looks](https://github.com/kylejcaron/increment/blob/0cee2804a7e2229f1c6bd48279f503d42458cebb/scripts/simulate_calibrated_looks.py).

In each table the first number is the calibrated row's and the second that of the index alone, on the same histories: those that taught a slope.

**A right index.** Effects of the past experiments spread over twice their error.

| Past experiments | Taught a slope | Held, usual change | Held, 2.5 times as large | Held, 25 times the users | Left out 0 with no effect | Found the usual change | Width over the index alone's, over waiting's |
|---|---|---|---|---|---|---|---|
| 4 | 0.26 | 0.994, 0.953 | 0.985, 0.950 | 0.998, 0.953 | 0.005, 0.048 | 0.102, 0.372 | 2.13, 1.59 |
| 6 | 0.47 | 0.984, 0.950 | 0.977, 0.951 | 0.994, 0.951 | 0.010, 0.050 | 0.177, 0.371 | 1.51, 1.13 |
| 12 | 0.85 | 0.979, 0.950 | 0.969, 0.951 | 0.992, 0.949 | 0.017, 0.049 | 0.257, 0.375 | 1.24, 0.93 |
| 30 | 1.00 | 0.968, 0.949 | 0.964, 0.950 | 0.991, 0.949 | 0.030, 0.048 | 0.318, 0.374 | 1.11, 0.83 |

Changed one at a time at 12 past experiments (effects all one way; three arms; sizes over a factor of 100; 500 or 200,000 past users; skewed spend; effects as large as their error, and four times), and at 100 past experiments, it held 0.964 to 0.984 for the usual change and left out 0 in 0.011 to 0.037 with no effect.

**A wrong index.**

| World | Past experiments | Held, usual change | Held, 25 times the users | Held, 2.5 times as large | Found the usual change |
|---|---|---|---|---|---|
| Weights confounded, effects one way | 12 | 0.978, 0.710 | 0.988, 0.093 | 0.958, 0.268 | 0.867, 0.924 |
| Weights confounded, effects one way | 30 | 0.970, 0.710 | 0.992, 0.093 | 0.953, 0.268 | 0.900, 0.924 |
| Weights confounded, effects both ways | 12 | 0.976, 0.624 | 0.975, 0.157 | 0.906, 0.324 | 0.633, 0.751 |
| Weights confounded, effects both ways | 30 | 0.967, 0.624 | 0.975, 0.157 | 0.855, 0.324 | 0.687, 0.751 |
| Weights confounded, 7 of 10 past changes without effect | 12 | 0.980, 0.819 | 0.982, 0.687 | 0.940, 0.716 | 0.298, 0.392 |
| Weights confounded, 7 of 10 past changes without effect | 30 | 0.967, 0.819 | 0.980, 0.684 | 0.922, 0.717 | 0.338, 0.395 |
| Every change also acts outside the columns, by 0.10 on average | 12 | 0.963, 0.486 | 0.971, 0.115 | 0.893, 0.527 | 0.670, 0.933 |
| Every change also acts outside the columns, by 0.10 on average | 30 | 0.956, 0.486 | 0.960, 0.115 | 0.852, 0.527 | 0.748, 0.933 |
| The same, by 0 on average | 12 | 0.969, 0.653 | 0.970, 0.182 | 0.961, 0.667 | 0.503, 0.933 |
| The same, by 0 on average | 30 | 0.962, 0.653 | 0.953, 0.182 | 0.960, 0.667 | 0.621, 0.933 |
| Users 30% above the past users' level | 12 | 0.977, 0.764 | 0.994, 0.056 | 0.965, 0.279 | 0.899, 0.931 |
| Users 30% above the past users' level | 30 | 0.969, 0.764 | 0.994, 0.056 | 0.967, 0.279 | 0.918, 0.931 |

**Past experiments kept because the index rose**, where the outcome moved by 1, 0.5 or 0 times what the index says.

| Outcome | Past experiments | Held, usual change | Held, 25 times the users | Found the usual change |
|---|---|---|---|---|
| 1 | 4 | 0.994, 0.955 | 0.996, 0.946 | 0.107, 0.386 |
| 1 | 12 | 0.977, 0.954 | 0.996, 0.946 | 0.286, 0.385 |
| 1 | 30 | 0.970, 0.954 | 0.994, 0.946 | 0.335, 0.385 |
| 0.5 | 4 | 0.997, 0.839 | 0.997, 0.310 | 0.034, 0.386 |
| 0.5 | 12 | 0.992, 0.840 | 0.994, 0.309 | 0.138, 0.385 |
| 0.5 | 30 | 0.985, 0.840 | 0.995, 0.309 | 0.217, 0.385 |
| 0 | 4 | 0.999, 0.614 | 0.998, 0.164 | 0.001, 0.386 |
| 0 | 12 | 0.996, 0.615 | 0.995, 0.164 | 0.004, 0.385 |
| 0 | 30 | 0.995, 0.615 | 0.993, 0.164 | 0.005, 0.385 |

**A change unlike the checked ones**, after 12 past experiments.

| The new change | Held |
|---|---|
| Moves the outcome and not the columns; the checked ones moved both, one way | 0.927, 0.491 |
| Moves the columns the other way than all the checked ones | 0.759, 0.484 |
| More buyers, and repeat revenue down by 10%, which no checked change had moved | 0.453, 0.421 |
| Repeat revenue alone down by 10% | 0.429, 0.419 |

**At weekly looks.** The largest share of experiments in which the true lift was outside the interval at any of 15 looks, out to three times the planned number, where 0.05 is promised; over 5,000 and 50,000 past users (one of them for the last two worlds) and plans of 16,000 and 100,000 users.

| World | Past experiments | No effect | Usual change | 2.5 times as large |
|---|---|---|---|---|
| A right index | 4 | 0.001, 0.017 | 0.001, 0.014 | 0.010, 0.022 |
| A right index | 12 | 0.002, 0.014 | 0.004, 0.013 | 0.009, 0.015 |
| A right index | 30 | 0.005, 0.015 | 0.006, 0.014 | 0.009, 0.014 |
| A right index | 100 | 0.010, 0.015 | 0.006, 0.014 | 0.009, 0.014 |
| Weights confounded, effects one way | 4 | 0.001, 0.018 | 0.004, 0.827 | 0.017, 0.955 |
| Weights confounded, effects one way | 12 | 0.004, 0.018 | 0.004, 0.827 | 0.016, 0.955 |
| Weights confounded, effects one way | 30 | 0.007, 0.018 | 0.007, 0.827 | 0.021, 0.955 |
| Weights confounded, effects one way | 100 | 0.011, 0.018 | 0.010, 0.827 | 0.023, 0.955 |
| Every change also acts outside the columns, by 0 on average | 4 | 0.000, 0.015 | 0.011, 0.761 | 0.016, 0.919 |
| Every change also acts outside the columns, by 0 on average | 12 | 0.000, 0.015 | 0.010, 0.761 | 0.010, 0.918 |
| Every change also acts outside the columns, by 0 on average | 30 | 0.000, 0.015 | 0.008, 0.761 | 0.008, 0.918 |
| Every change also acts outside the columns, by 0 on average | 100 | 0.000, 0.015 | 0.009, 0.761 | 0.007, 0.918 |
| Weights confounded, effects both ways | 4 | 0.000, 0.013 | 0.003, 0.734 | 0.023, 0.884 |
| Weights confounded, effects both ways | 12 | 0.002, 0.013 | 0.006, 0.735 | 0.050, 0.885 |
| Weights confounded, effects both ways | 30 | 0.003, 0.013 | 0.008, 0.735 | 0.079, 0.885 |
| Weights confounded, effects both ways | 100 | 0.004, 0.013 | 0.008, 0.735 | 0.118, 0.885 |
| A right index, skewed spend | 4 | 0.000, 0.005 | 0.001, 0.013 | 0.007, 0.026 |
| A right index, skewed spend | 12 | 0.000, 0.007 | 0.004, 0.012 | 0.016, 0.027 |

What falls short of 0.95:

- **Much larger changes under a wrong index.** Where one column has too much weight, the distance from the line grows with the change, and the interval takes it to be the same at every size. Of the changes 2.5 times the usual size it held 0.85 to 0.94 in three worlds of six, and fewer after more past experiments, since the interval narrows and the distance does not. At looks it missed them in up to 0.118 of experiments, where 0.05 is promised.
- **Changes unlike the checked ones.** Nothing in the past experiments shows how they differ.

Rows tested at a smaller level, as one of five secondaries (0.01) or of ten segments (0.005), missed at looks in at most 0.006 of experiments for a change of the usual size.

The guide's table comes from `validation/studies/surrogate_checks.py`, which draws the effects and their errors and no users. It is run again with `python -m validation surrogate_checks`.

## References

- Athey, S., Chetty, R., Imbens, G. and Kang, H. Estimating Treatment Effects using Multiple Surrogates: The Role of the Surrogate Score and the Surrogate Index. arXiv 1603.09326.
- Zhang, V., Zhao, M., Dimakopoulou, M., Le, A. and Kallus, N. Evaluating the Surrogate Index as a Decision-Making Tool Using 200 A/B Tests at Netflix. arXiv 2311.11922.
- The pooled interval, the spread and the test of no spread (Hartung and Knapp; DerSimonian and Laird; Cochran) are derived in [heterogeneity.md](heterogeneity.md) §2 and §3. Uneven arms are weighted by their units, as §3 says.
