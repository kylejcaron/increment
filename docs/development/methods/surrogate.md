# Surrogate index: the method

How `incr.surrogate` fits a prediction of a long-term outcome, how `incr.long_term` reads an experiment through it, and how `incr.surrogate.check` tests it on past experiments. The guide is [long-term effects](../../guides/long-term.md); what the method cannot show is in [limitations](../../limitations.md#surrogate-indexes). Code: `increment/surrogate/index.py` (fit, file, score), `unit.py` (the row), `past.py` and `record.py` (the check), `increment/pool.py` and `increment/least_squares.py`.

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

The fit also keeps each input's mean and standard deviation among past users.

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

**Added to the users' error.** The total variance is `v_c + v_t + Var_w`, where `v_a` is the sampling variance of arm `a`. History and experiment may share users: if the history was complete before anyone was assigned, assignment is independent of it, so the arms' difference of means has mean zero given the history and is uncorrelated with the history's errors. Both sources are in the bound of Athey and others (Theorem 2).

**Reference.** Student's t. The degrees of freedom are those of the three parts by Satterthwaite's rule:

```
ν = (v_c + v_t + w)² / (v_c²/(n_c−1) + v_t²/(n_t−1) + w²/(n−p−1))        w = Var_w
```

The code applies the two-part rule twice (the arms, then the result with `w`), which is exactly this. `n − p − 1` is the history's residual degrees of freedom. It is an approximation, since HC2 errors have no exact t; the simulation measures it.

**Covariate.** With `covariate=`, `m` and `d` are adjusted by the core's shared slope (`slope` in `increment/compare.py`): `m_a − θ (x̄_a − x̄)`. The adjustment is linear in the outcome, so the adjusted difference of the index is the weighted sum of the adjusted differences of its inputs, and `g_b` uses the adjusted means.

**An arm without spread.** Whether there is an estimate, and whether a lift is withheld for it, is what `incr.mean` would say of the scored column. The weights' error widens an interval that the arms give; it does not make one. The lift is withheld where either arm's mean index is not positive, or where it is unreliable by the whole error.

**Finding.** The method is `index` and the finding `reported`, checked or not. The row has a level, a side and a p-value as a mean without a role does, and no word of "higher" or "lower". Where `by=` selects rows under a false-discovery rate, long-term rows are a family of their own: they conclude nothing, so beside the other metrics they would use up rejections that no claim shows, and change what those metrics claim.

**Full detail** adds `furthest_input` and `furthest_input_shift`: the input `j` with the largest `|m_cj − mean_j| / sd_j` against the past users' mean and standard deviation, and that ratio. It decides nothing.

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

**Over experiments**, one gap each, on each scale: the average with the Hartung and Knapp interval, the spread by DerSimonian and Laird, and Cochran's test of no spread, as the package pools segments ([heterogeneity.md](heterogeneity.md) §2 and §3; `increment/pool.py`). Arms of one experiment share a control, so pooling arms would count an experiment several times. Below three experiments nothing is pooled. A spread is stated as a size only where the test rejects; otherwise the experiments differ by no more than chance explains.

**Arms beyond their own error.** The share of arms with a lift gap for which `|gap| > z_{1−α/2} · se`, on the difference where no arm has a lift. The print, `print(index)` and the note of a checked index give the count, from one experiment on. About `α` of them should be, on average; arms of one experiment share a control, so the share varies more than for separate experiments. It needs no pooling.

**Calls.** For each arm, the outcome's own test and the test the row of §2 would have, two-sided, weights' error included: `higher`, `lower` or `inconclusive` at `α`, on the lift where both have one and else on the difference. The check prints the 3×3 table; the share that agree; the share that would agree by chance, `Σ_c p_c q_c` over the three calls, with `p` the outcome's shares and `q` the index's; and with `better=`, the precision and recall of the call to launch. A wrong weight shows only where the index's columns move; the print says in how many arms the index itself is seen to.

**An arm or experiment without an estimate** (too few users, or none) keeps its reason and is left out of the average, the share and the calls. An arm without one is not added into its experiment's gap.

**The same index.** `+` and `with_check` require the same outcome and columns, and the same constant and weights to nine digits (`math.isclose`, `rel_tol=1e-9`, `abs_tol=1e-12`); otherwise `conflicting_option`. The outcome counts because every scored column has constant 0 and weight 1. `+` also wants the same `alpha` and `better`, and no experiment named twice.

## 4. What segments and summaries answer

**Segments.** The weights' error is shared by all rows of one metric and cancels in a difference of segments where they move the same inputs, so `incr.heterogeneity` compares segments by their users' errors alone. Its pooled intervals therefore leave that error out. In a simulation they covered 0.60 with 500 past users, 0.85 with 2,000, and near the level with 5,000. A note says so.

**A result's full-detail frame** does not hold the errors of the users alone, so `incr.heterogeneity` on the frame compares segments by the wider errors and has no note: it is conservative where the result is not.

**Summaries.** A summary holds the sums of the columns of the index, not its weights, so it answers any index over the same columns, covariate and `missing=`. `incr.Summary.from_stats` holds one column and cannot.

## 5. Not in the interval

- How far the four conditions are from true: the change reaching the outcome only through the inputs, the weights being what moving a column does, the outcome being a line in them, and the experiment's users being like the past ones.
- The error of a model that scored a column, for a scored index.
- The result of a check: the check never moves or widens a row.

## References

- Athey, S., Chetty, R., Imbens, G. and Kang, H. Estimating Treatment Effects using Multiple Surrogates: The Role of the Surrogate Score and the Surrogate Index. arXiv 1603.09326.
- Zhang, V., Zhao, M., Dimakopoulou, M., Le, A. and Kallus, N. Evaluating the Surrogate Index as a Decision-Making Tool Using 200 A/B Tests at Netflix. arXiv 2311.11922.
- The pooled interval, the spread and the test of no spread (Hartung and Knapp; DerSimonian and Laird; Cochran) are derived in [heterogeneity.md](heterogeneity.md) §2 and §3.
