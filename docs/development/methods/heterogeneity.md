# Do effects differ between segments: the method

What 0.1 (tag `answer-key-2026-12-25`) computes from the rows of a comparison by segment, and in planning such a comparison; written so that it can be implemented without reading that code. "Ran" means 0.1 was run and its result is saved; "read" means the code was read. How the rows by segment come about is `docs/development/methods/segments.md`; the plain comparison is `docs/development/methods/plain.md`.

**File keys**, in 0.1 under `increment/`: `het` breakout/heterogeneity.py · `meta` estimation/meta.py · `rol` breakout/rollout.py · `est` estimation/rollout.py · `be` breakout/estimates.py · `pw` power/pairwise.py · `pc` power/core.py · `ps` power/_shared.py · `cr` estimation/conversion_route.py · `rr` estimation/_readout_refusals.py. `guide` is docs/guides/heterogeneity-and-rollout.md.

**Notation.** `K` segments; segment `k` has an estimate `y_k` with standard error `s_k` and variance `v_k = s_k²`; its true effect is `θ_k`. `w_k = 1/v_k`. `τ` is the standard deviation of the true effects between segments. `z(a)`, `t(a, f)` are the values with upper tail `a`. On the relative scale `y` is the logarithm of the ratio of the arms.

## Where documents and code disagree (the code wins)

| Document says | Code does |
|---|---|
| the interval of a shrunken effect is an interval of the posterior (`het` field text) | a Normal interval around the posterior mean with the posterior standard deviation (guide says so too); §4 |
| "a tau posterior that cannot be integrated is refused" (`meta` text) | `segment_heterogeneity` withholds the shrunken rows and warns; only rollout raises; ran: `doc.unresolved_posterior` |
| a joint test should be used when scanning pairs (`het:345`) | nothing stops the user from running every pair; no correction, no warning |
| the power of Q under a random spread is right to 4% for variances up to 8 times apart (`pc` text) | off by +10% for errors 0.5, 0.6, 0.7 with a spread of 0.7 at `alpha` 0.1 (0.420 against 0.381 in 1,000,000 draws), by +24% for 0.5, 1, 1.4 with a spread of 1.5 at 0.05; within 2% when the spread is no larger than the errors |
| shrunken intervals cover 94 to 98% (`meta` text) | 93.1% (±0.15) with twelve segments, a spread of 0.03 and errors from 0.013 to 0.040, exactly Normal estimates, 4,000 draws; 93.7% with six and 0.05; 95.1% with three |
| rollout reads "relative moments only" | a family on the absolute scale gives no row and no message; ran: `doc.absolute_families_not_priced` |

## Behaviour that looks like a defect (each ran)

1. A small `alpha` crashes the pooled effect with an uncoded `OverflowError`: at `1e-5` with two segments, `1e-17` with five (`directed.small_alpha`). Long before that its upper end is meaningless: a lift of 6.8e13 at `alpha=0.001` with two segments.
2. A baseline mean whose square is no float crashes the three pairwise solvers (`ZeroDivisionError`, `directed.pairwise_float_limits`).
3. Rollout gives two empty lists for the rows of a sequential plan, which the other two calls refuse.
4. An unusable prior scale is refused by the test always, by rollout only if some group is priced, and under two codes.
5. `rollout_cost="0.02"` is read letter by letter as metric names; `True` is a cost of +100%.
6. A segment contrasted with itself gives 0 with the interval of two independent segments.
7. A metric for which a decrease is good refuses the pricing of every other metric in the result.
8. The posterior of `τ` is given up on inputs that can be integrated: a spike in the tail of the prior, such as estimates millions of standard errors apart with the default prior (`doc.unresolved_posterior`; §4, "when it fails").
9. Fewer than two usable segments give no row and no message (`missing.too_few_live_segments`).
10. The size of a pairwise plan depends on where its search starts: dividing whole units over segments makes the power wobble with the size (§7.3).

## Where 0.2 differs on purpose

Ruled after an independent review. Sections 1 to 7 give 0.1's rules, and the comparison with 0.1 ran with them switched on; these replace them for a user. The exception is the errors measured on few units: §2, §5 and §7 give 0.2's rules, and the first three rows below say what 0.1 did.

| 0.1 | New | Why |
|---|---|---|
| the p-value of `Q` is chi-square, errors known (§2) | Welch's F, by each segment's degrees of freedom | known errors against Welch's: a difference found in 17.0% against 4.9% of experiments without one, at 10 segments of 5 units an arm (10,000 experiments) |
| the contrast is Normal, errors known (§5) | Student's t at Welch–Satterthwaite degrees of freedom | known errors against Welch's: with two segments of 5 units an arm and no effect, a difference in 6.8% against 4.5% of experiments (10,000 experiments) |
| the pair is planned Normal, errors known (§7) | the noncentral t at the planned degrees of freedom | known errors against Welch's: the analysis uses Student's t, which keeps false findings at 4.5% where known errors give 6.8% (two segments of 5 units an arm, 10,000 experiments) |
| the prior scale `S = 0.30` is read in the unit of each scale (§4) | a share of control's mean on both. On the additive scale `S = 0.30·|m|`, `m` the mean of the segments' control values weighted by their units (equal weights if any count is missing). `prior_spread={"diff": s}` gives `s` in the metric's units | the shrunken differences changed with the unit; 95% intervals covered 24% (four segments, spread 10, error 2.5, control 200), now 95.0% |
| | no shrunken differences, reason `no_scale`, when a control value is unknown; or `√(Σn²v)/Σn ≥ |m|/2`; or `|m| < ½ Σn|m_k|/Σn`, where segments above and below zero cancel | a mean at or near zero is no scale |
| a rollout says no more than its verdict (§6) | each segment has the chance `E[Φ((m_k − c)/hypot(√V_k, h_k))]` over `p(τ)` that it gains more than the cost, with `h_k` the shared error of §4. The words say "gains" from 95% on, "expected to gain" from 50%, else nothing. The verdict says the same: `gains` with a value above zero and a chosen segment at 95%, `expected_gain` with such a value and none, `no_gain` for `no_net_benefit`, `not_evaluated` for `refuse` | with no effect anywhere the value is above zero about half of the time |
| a metric without a direction is priced as if higher were better | refused; uptake, which has no good side, is left out | a slower page was recommended |
| a small segment's caution stays with the rows | it comes along with every answer | errors of few units are uncertain; the shrunken effects and the rollout take them as known |
| the pooled interval of two segments (§3) | none, reason `interval_needs_three_segments` | it has one degree of freedom: +10% and +5% with errors of 0.02 give −20% to +44% |
| a reason beside a missing `I²` | none | nobody misses a number that is not shown |
| a contrast of rows that the exact test decided is refused (§5) | the error from the counts, as in §2, on both scales | conversions could not be contrasted at any size. From 10 expected conversions per cell the 95% interval held the truth in 94.3 to 95.7% of 400,000 draws, and with 2 to 5 in 94.5 to 99.7% |
| `cost`, a lift (§6) | `cost_lift`, or `cost_diff` in the metric's units. With the latter §6 runs on the differences: `y = diff`, `v` its variance, `c = cost_diff`, `S` a share of control's mean | money per user was read as a lift |
| chosen: `y_k > c` (§6) | chosen: `y_k > c`, a chance of at least 95% and a value above zero. The value still sums over `y_k > c`, counted in `above_cost` | a program filters on it |
| clusters are not looked at | refused unless the segments' clusters add up, in each arm, to all there are (all a trigger picked, where one is declared), for a metric that leaves no unit out | a cluster in two segments makes their errors dependent |
| a segment against itself: 0, with the interval of two independent segments (§5) | refused | it is no comparison |
| an interval's end past the floats refuses the call (§9) | the row lacks it, reason `not_representable`; only a contrast is refused | one metric should not cost the others |

## 1. The data

One row per metric, treatment arm, segment, and under an encouragement estimand. A **group** is the rows that share everything but the segment (`het:660`); each group is answered by itself. Rows of different runs merge silently (`guide`: do not do it).

What is read of a row (`be:2196-2221`, `het:985-998`):

| Scale | Row | `y`, `s`, `ν` |
|---|---|---|
| relative | an ordinary one | the log ratio and its standard error, as estimated: before any prior, whatever the level, side, null, role or selection of the row |
| relative | a conversion decided by the exact test, `x_t` of `n_t` and `x_c` of `n_c` | `y = ln x_t − ln n_t − ln x_c + ln n_c`, `v = 1/x_t − 1/n_t + 1/x_c − 1/n_c`, both summed exactly. No `y` if `x_t = 0`, `x_c = 0` or `v ≤ 0` |
| additive | any | the difference and its standard error; for a conversion decided by the exact test `s² = r_t(1−r_t)/(n_t−1) + r_c(1−r_c)/(n_c−1)` |
| either | any | `ν`, the degrees of freedom of `s`: the row's `log_lift_df` or `diff_df`; for a long-term row that of its users' own error. Infinite where none is held: a conversion decided by the exact test, an encouragement's effect on takers over single units, uptake over single units where it has no lift, a table without the column or with a blank cell, a result saved without it |

Under an encouragement the effect on takers (`late`) and uptake are read the same way. 0.1 keeps the two scales of `late` as two families; the numbers are the same.

**A segment takes part** on a scale if `y` is finite and `0 < v < ∞`. The others are counted in two ways (`het:943-1021`):

- *lost to counts*: no units in an arm, or too few (reasons `few_units`, `no_control_arm`, `no_treatment_arm`). Arm sizes say nothing about the effect, so the rest is still a fair picture.
- *lost to outcomes*: any other reason, or no usable variance on this scale. Leaving these out depends on what was measured, so what describes the spread over **all** segments is withheld (§2).

Estimates made elsewhere enter as the same rows: a point and its standard error for each segment, one row a segment for each metric, estimand and arm.

A table of estimates may hold `log_lift_df` and `diff_df`, each at least 1 or empty. A segment's `log_lift_df` is the counterpart of `lift_df` in `incr.sitewide`, the degrees of freedom of the lift's error; the two names coexist.

In a result's full detail and in a table of estimates, `log_lift_se` is the standard error of `ln(1 + lift)`, not of the lift. From the lift's own error: `log_lift_se = se(lift)/(1 + lift)`, to first order.

## 2. Is there a difference: Cochran's Q

For each group and scale with `K ≥ 2` segments taking part (`meta:160-203`), `alpha` two-sided (default 0.05):

| Number | Formula |
|---|---|
| fixed-effect mean | `m = Σ w y / Σ w` |
| `Q` | `Σ w (y − m)²` |
| `h_k` | `1 − w_k/W`, `W = Σw` |
| `Λ` | `Σ h_k²/ν_k` |
| statistic | `F = Q / ((K−1) + 2(K−2)Λ/(K+1))` (Welch 1951) |
| second degrees of freedom | `f = (K²−1)/(3Λ)` |
| p-value | `P(F_{K−1, f} > F)`, under equal effects and Normal estimates. `P(χ²_{K−1} > Q)`, the known-error value, where `Λ = 0` or `f > 1e100` |
| `τ²` (DerSimonian and Laird) | `max(0, (Q − (K−1)) / (Σw − Σw²/Σw))` |
| `I²` | `max(0, (Q − (K−1))/Q)`, 0 when `Q = 0`. Only for `K ≥ 5`: with equal effects it exceeds 25% in 21 to 26 of 100 experiments |
| ends of `I²` (Higgins and Thompson 2002) | none for `K = 2`. `H = max(1, √(Q/(K−1)))`; `e = ½(ln Q − ln(K−1))/(√(2Q) − √(2K−3))` if `Q > K`, else `e = √( (1/(2(K−2))) (1 − 1/(3(K−2)²)) )`. Ends of `H`: `max(1, exp(ln H − z e))` and `exp(ln H + z e)`, `z = z(alpha/2)`; each becomes `max(0, 1 − 1/H²)` |

With two segments `F = Q` and `f = (v_1+v_2)²/(v_1²/ν_1 + v_2²/ν_2)`: the t test of §5. The row shows `q`, on which `F` is built, so `p_value` is not the chi-square tail of `q`. `τ²`, `I²` and its ends take the errors as known.

If a segment was lost to outcomes, `τ²`, `I²` and its ends are withheld; `Q`, its p-value and the pooled effect stay (`het:1024-1027`). The reason recorded for a missing `I²` is that, or else fewer than five segments.

Both scales are answered, because equal ratios are not equal differences when segments have different averages.

## 3. The pooled effect

Hartung, Knapp, Sidik and Jonkman (`meta:955-1000`): `u_k = 1/(v_k + τ²)` with `τ²` of §2 (also when it is withheld), `μ = Σuy/Σu`, `V = Σ u (y−μ)² / ((K−1) Σu)`, interval `μ ± hypot(t(alpha/2, K−1) √V, t_s(alpha/2) h)`, where `h = Σ (u_k/Σu) s_k`, and `t_s` has the index's residual df, its units less its weights less 1. No floor on `V`.
`s_k` is the shared error of row `k`: the part of its error that its users' error leaves out, `√(own² − users²)`, zero when either is missing. The test and the spread of §2 and the comparison of §5 leave it out.
`h` takes the parts to move all together, an upper bound since no weight is negative: segments that move different inputs, or move them opposite ways, get a wider interval than they need. It is the index's error and not estimated from the `K` segments, so it has its own reference: the interval then holds at least its level wherever each part alone does. On `t(K−1)` for both, with three or four segments and a well-known shared error, it covered 0.97 to 1.00.

If `V < 1e-8 / Σu`, the segments are the same to rounding: the first term is `z(alpha/2)/√Σu`, with a warning. On the relative scale the point and both ends are shown as `e^x − 1`.

With three or four segments this interval can be too narrow (`docs/limitations.md`).

## 4. Shrunken effects

A segment's own estimate is pulled toward the others by as much as the data say the segments are alike. Morris (1983), with `τ` integrated out (`meta:880-950`):

- Given `τ`: `u_k = 1/(v_k+τ²)`, `μ(τ) = Σuy/Σu`, `λ_k = τ²/(v_k+τ²)`; `θ_k` is Normal with mean `μ + λ_k(y_k−μ)` and variance `λ_k v_k + (1−λ_k)²/Σu`, and carries the shared error `h_k = λ_k s_k + (1−λ_k) Σ(u/Σu) s`.
- Weight of a `τ`: `p(τ) ∝ exp(−τ²/(2S²)) · Π(v_k+τ²)^{−1/2} · (Σu)^{−1/2} · exp(−½ Σu(y−μ)²)`: a half-Normal prior with scale `S` times the likelihood with the mean profiled out.
- Averages over `p`: the shrunken effect `E θ_k`; its variance `E[var + h_k²] + Var[mean]`; the weight `E λ_k`; the pooled mean `E μ`.
- Interval: `Eθ_k ± z(alpha/2) √Var`. A Normal summary, not quantiles of the posterior.

`S` is 0.30 by default, on the scale of the estimates: right for a log ratio, and far too narrow for most additive effects, which it shrinks hard. One `S` serves both scales of a call.

**The integral** must be right to about 1e-9; how is free. 0.1 refines a quadrature until two levels agree to 1e-6, so its values are in fact good to about 1e-12. What works: units of the smallest `s`; `τ = c·sinh(t)` with `c = min(S, 1)` in those units; everything as logarithms; find the stretch of `t` where the density is within `e^{−45}` of its top; then the trapezoid rule, halving the step until all averages agree to 1e-9. The integrand is an even function of `t` that dies at both ends, for which the trapezoid rule converges faster than any power: 128 steps suffice in nearly every case.

**When it fails:** the spread of the estimates or the ratio of the errors is beyond about 1e150, or the density's own rounding (its logarithm is a sum of terms as large as `Σu(y−μ)²`) spoils the averages. Then this scale has no shrunken effects; everything else stands. 0.1's method also fails on narrower inputs (defect 8).

A segment that does not take part has neither its own effect here nor a shrunken one, only the reason.

A ratio's segment that the selection alone withholds (plain §6.4, at the family's level) takes part with the errors of its own first cut: that cut comes only to segments with large effects, and whether a segment takes part must not depend on its effect.

## 5. Two segments against each other

`y_a − y_b ± t(alpha/2, ν_ab) √(v_a + v_b)` (0.1: `meta:208-232`, `het:287-437`), `ν_ab = (v_a+v_b)²/(v_a²/ν_a + v_b²/ν_b)` (`welch_df`); Normal where neither row has degrees of freedom. Segments share no units, so the errors add up. On the relative scale the three numbers are shown as `e^x − 1`: the ratio of the two ratios, `(1+lift_a)/(1+lift_b) − 1`. The scale is that of the rows chosen: in 0.1 `late` and uptake have a family on each scale, everything else a relative one.

It is refused where the exact test decided a row: its set of lifts comes with no error, and counts that small are not Normal. The test of §2 does use the approximate error of §1 there, because it is an approximation throughout.

For one pair chosen beforehand. Over all pairs, §2 is the test.

## 6. Which segments to roll out to

On the relative scale only (`est`, `rol`). `cost` is the lift below which rolling out does not pay, default 0, one number or one per metric; `c = ln(1 + cost)`. A higher metric must be better.

| Number | Formula |
|---|---|
| chosen | `y_k > c`: the value of a set of segments is the sum over its members, so this set has the largest |
| offset | `(c − E μ)/√(mean of σ_k²)`, `E μ` of §4, `σ_k² = v_k + s_k²` the variance of the segment's own estimate |
| raw value | `Σ over chosen (y_k − c)` |
| selection bias | `Σ over all k of σ_k² · E[ φ((c − m_k)/ω_k) / ω_k ]`, `ω_k² = σ_k² + V_k + h_k²`, with `m_k`, `V_k`, `h_k` those of §4 given `τ`, `φ` the Normal density, `E` over `p(τ)`. It is the posterior mean of `σ_k φ((c−θ_k)/σ_k)`, the bias of keeping an estimate only when it exceeds `c` |
| value | raw value − bias |
| share | bias / raw value; none when nothing is chosen |

| Verdict | When |
|---|---|
| withheld (`refuse`) | offset ≥ 2: the cost lies so far above a typical segment that what exceeds it is mostly noise. No value is given; the chosen set is shown as evidence only |
| `rollout` | value > 0 |
| `no_net_benefit` | value ≤ 0: not a forecast of a loss |

Every segment counts the same, however many units it has. The limit 2 was measured in simulation (`est` text): the corrected value keeps at most a quarter of the bias, and at most 2.3% of healthy cases are withheld. That was for segments that share no error. An integral that fails (§4) raises.

## 7. Planning

### 7.1 The power of Q

Given the errors `s_k` a design would give (`pc:5073-5210`), and `x = χ²` value with upper tail `alpha` at `K−1`:

| Question | Power |
|---|---|
| the effects are exactly `θ_k` | `P(χ'²_{K−1}(L) > x)`, `L = Σ w (θ − θ̄)²`, `θ̄` weighted by `w`. Exactly 1 when `√L ≥ √x + 40` or `L` is no float |
| effects vary with standard deviation `τ` | equal variances (to 1e-12 relative): `P(χ²_{K−1} > x/(1 + τ²/v))`, exact. Otherwise `L = τ²(Σw − Σw²/Σw)` in the formula above, an approximation: see the first table |

This plans the test with each error taken as known, while `test` allows for errors measured on few units (§2): below about 50 units an arm it promises too much.

### 7.2 Two segments: the variance

Segment `a` holds the share `q_a` of the whole experiment, `b` holds `q_b`; `q_a + q_b ≤ 1` (to 1e-9). `θ = ln((1+r_a)/(1+r_b))` is the contrast of §5. With `V = v/m²` per unit from the segment's baseline (after covariate, factor and clusters, planning §1.5), used for **both** arms:

`var = V_a(1/n_at + 1/n_ac) + V_b(1/n_bt + 1/n_bc)`

The degrees of freedom are Welch–Satterthwaite's over the four cells: with `c = V/n` of a cell and `m` its units, or its clusters `ceil(n/size)` when clusters were assigned, `ν = (Σc)² / Σ c²/(m−1)`. A clustered pair is analysed on the difference, as the lift of a row over clusters has no error.

The four cells are whole units: each arm is divided over `a`, `b` and the rest by highest averages (Jefferson): start from `floor(n q)` in exact fractions, then give the units left one at a time to the largest `q/(count+1)`, the earlier on a tie (`pw:246-262`). Treatment has `n_t` units and control `max(2, ceil(n_t(1−p)/p))` for a treatment share `p`.

Every cell needs 2 units; 2 clusters (`ceil(n/size)`) when clusters were assigned; and for a conversion decided by counts `2·max(412, ceil(145 z(tail)⁴))` units, so that the segment's rows are not decided by the exact test, which §5 cannot contrast (`pw:437-456`, `cr:161-167`).

### 7.3 The three questions

- **Power:** the noncentral t at `ν`, centred `θ/√var` standard errors from 0, both tails when two-sided. At 5 units an arm a segment a plan promises 3.6 to 3.8 points more than the contrast gives.
- **Size:** the smallest `n_t` with the power, searched up or down in doubling steps, then by halving, from the closed form `(z(tail) + z(1−power))² (V_a/q_a + V_b/q_b)(1 + p/(1−p))/θ²` (both tails counted, when two-sided). Because cells are whole units the power is not quite monotone in `n_t`, so another start can end a few units away.
- **Smallest effect:** the first float `r` with `ln(1+r)` found with the power; an increase, or a decrease when the test looks for one. None when the power asked for is at most the power at no difference, or when no float is large enough.

`r = (1+r_a)/(1+r_b) − 1` is what a plan reports. Quantiles, sequential plans, shifted nulls and forced exact tests have no such plan.

The t plan asks for more units than 0.1's Normal one: 1 or 2 an arm where segments are of similar size, more with a small segment or a strict level, and most over few clusters. Units an arm for 80% power at `alpha=0.05`, equal arms, a mean with sd 0.3 of its average:

| Pair | Normal | t |
|---|---|---|
| halves, clusters of 20, ICC 0.1, lift 0.1 | 1,805 | 1,824 |
| halves, clusters of 20, ICC 0.1, lift 0.5 | 100 | 122 |
| halves, clusters of 100, ICC 0.05, lift 0.2 | 1,012 | 1,119 |
| halves, clusters of 1,000, ICC 0.02, lift 0.1 | 13,052 | 14,008 |
| halves, clusters of 1,000, ICC 0.05, lift 0.3 | 4,183 | 5,461 |
| shares 0.9 and 0.05, lift 0.1 | 3,298 | 3,312 |

## 8. Missing numbers

| Situation | What is missing |
|---|---|
| fewer than 2 segments take part on a scale | everything on that scale |
| a segment lost to outcomes | `τ²`, `I²` and its ends |
| `K < 5`; `K = 2` | `I²`; and its ends |
| §4 fails | shrunken effects of that scale; the value of a rollout |
| offset ≥ 2 | the value, the bias and its share |
| nothing chosen | the bias's share |

## 9. Refusals

`V` protects validity, `I` is hygiene. All ran.

| Condition | 0.1's code | Kind |
|---|---|---|
| rows of a sequential plan, for the test and the contrast | `sequential.route.unsupported`, `breakout.segment_contrast_reference_fixed_horizon` | V |
| `alpha` not in (0, 1), or `alpha/2` is zero | `estimation.meta.alpha_strictly_between`, `.alpha_too_small` | I |
| prior scale not finite and positive | `breakout.tau_prior_scale`, `estimation.meta.tau_prior_scale` | I |
| contrast: a segment is absent, or rows of two groups fit | `breakout.segment_contrast_expected`, `.segment_contrast_dimension` | V |
| contrast: a segment without an estimate | `breakout.segment_contrast_estimate` | I |
| contrast: decided by the exact test | `breakout.segment_contrast_reference_fixed_horizon` | V |
| cost not finite or ≤ −1; a cost for an unknown metric | `breakout.rollout_cost_rollout`; `.rollout_cost_names` | I |
| rollout of a metric for which higher is not better | `breakout.price_rollout_metrics` | V |
| rollout: §4 fails | `estimation.meta.posterior_integration_unresolved` | V |
| `Q` or an interval is no float | `estimation.meta.tau2_finite`, `estimation.tails.unresolvable` | I |
| §7.1: fewer than two errors; lengths differ; an error not finite and positive; an effect not finite; `τ < 0` | `power.need_least_segments`, `.theta_var_same`, `estimation.meta.var_finite_strictly`, `power.theta_contains_non`, `.tau_b` | I |
| §7.2: a share not in (0, 1); shares above 1 together | `power.q_a`, `.q_b`, `.q_a_q` | I |
| size: no difference to find, or on the side not tested | `power.r_a_r`, `.r_a_below`, `.r_a_above` | V |
| size: the effect is too small for any number of units | `power.segment_pairwise_contrast_range` | I |
| arms too small for the cells of §7.2 | `power.segment_pairwise_achieved_n_per_arm_too_small`, `.segment_clustered_baseline`, `.segment_pairwise_reference_floor` | V |
| a baseline with an uptake or an eligible share | `power.segment_pairwise_solvers` | V |
| a table's `diff_df` or `log_lift_df` below 1 or not finite | `out_of_range` (new in 0.2) | I |
| a variance that is zero as a float | `power.segment_pairwise_variance_underflow` | I |
| sequential, additive scale, shifted null, quantile, exact test forced, percentile cap | `power.supports_fixed_horizon`, `.power_solvers_relative`, `.segment_pairwise_*`, `readout.metric.*` | V |
| conversion: a lift that takes a rate to 1 or above | `power.segment_pairwise_reference_degenerate`, `power.bounded_metric.rate_above_one` | V |

## 10. Numerical care that changes a shown number

- Chi-square, Normal and Student values and tails come from the survival side; `1 − alpha` is never formed.
- The moments of an exact conversion are summed exactly; with floats the last two digits of `v` move.
- `e^x − 1` and `ln(1+x)` by `expm1`, `log1p`.
- The relative estimate of a row is shown after a flat prior of width 1e6 (plain §4.1); reading it back from the shown lift moves `y` by at most 3e-13 of itself.
- Saved values that are rounding noise: `Q` of identical segments (about 1e-32), and p-values beside it.

## 11. Not carried

| 0.1 | Instead, or what is lost |
|---|---|
| the unshrunken interval made again at another `alpha` (`het:775-873`), or withheld | the interval of the analysis is shown as it is; for another level, the analysis at that `alpha` |
| `baseline`, role, selection, family columns copied onto each segment | they are on the analysis's own rows |
| errors solved back from an interval for rows saved without their moments | a saved result keeps the errors |
| costs and directions declared in definitions | `cost=`, and `better=` on the metric |
| the array functions `cochran_q`, `hksj_pooled_mean`, `marginalized_segment_intervals`, `segment_rollout` and their classes | the same calls on a table of estimates, a row for each segment: `segment`, and `lift` with `log_lift_se` or `diff` with `diff_se` |
| a refusal when the two lifts of a pairwise plan take a rate above 1 | only their ratio is asked for; the user checks the rates |

## 12. Does it hold

Share of experiments without an effect in which a difference is found, at `alpha=0.05`: known errors (chi-square) / Welch's. Values close to Normal, 10,000 experiments a cell (standard error 0.2 points at 5%, 0.4 at 17%); "1:4" is control four times treatment.

| units an arm a segment | arms | scale | K=2 | K=5 | K=10 |
|---|---|---|---|---|---|
| 5 | equal | diff | 6.8 / 4.5 | 11.6 / 4.3 | 17.0 / 4.9 |
| 5 | equal | lift | 6.6 / 4.3 | 11.1 / 3.9 | 16.1 / 4.5 |
| 5 | 1:4 | diff | 7.1 / 4.7 | 12.4 / 5.0 | 17.9 / 5.7 |
| 5 | 1:4 | lift | 6.9 / 4.5 | 11.9 / 4.7 | 17.1 / 5.3 |
| 20 | equal | diff | 5.1 / 4.7 | 6.0 / 4.8 | 6.6 / 4.8 |
| 20 | 1:4 | diff | 5.2 / 4.8 | 6.7 / 5.1 | 7.3 / 4.9 |
| 200 | equal | diff | 5.1 / 5.0 | 5.3 / 5.2 | 5.2 / 5.1 |
| 5000 | equal | diff | 5.0 / 5.0 | 5.2 / 5.2 | 5.1 / 5.1 |

Power against an effect that a test with known errors finds in 80% (4,000 experiments a cell; equal arms, `diff`; the known-error figure includes its excess false findings): at 5 units an arm 79.0 / 72.0, 82.2 / 65.2 and 86.9 / 63.5 for K = 2, 5 and 10; at 20, 78.0 / 77.0, 79.4 / 76.7 and 80.8 / 76.4; from 200 within 0.5 point.

**Revenue-like values** (lognormal(0, 1), skewness 6.2; 10,000 experiments, standard error up to 0.4) are not fixed, on the lift:

| units an arm a segment | arms | K=2 | K=5 | K=10 |
|---|---|---|---|---|
| 5 | equal | 13.2 / 9.5 | 26.4 / 12.6 | 41.5 / 17.3 |
| 20 | equal | 8.5 / 7.9 | 12.2 / 10.2 | 17.5 / 13.6 |
| 200 | equal | 5.7 / 5.6 | 6.2 / 6.2 | 6.5 / 6.3 |

At 5 and 20 units Welch's test on `diff` is then conservative (1.2 to 4.0%). The excess on the lift lies in each segment's own log-ratio estimate. Where the small arm varies three times as much as the large one (5 treated beside 20, ten segments, Normal values, 10,000 experiments) Welch's finds 7.8%.

**How far a p-value moves** against the known-error one, for those between 0.01 and 0.10: at 200 units an arm the median is 1.007 to 1.044 times as large over K = 2 to 10, and a finding is lost in 0.05 to 0.29% of experiments; at 5,000 the median is 1.0003 to 1.0017 times as large.

## References

- Welch, B. L. (1951). On the comparison of several mean values: an alternative approach. *Biometrika* 38, 330–336.
- R, `oneway.test(var.equal = FALSE)`, and statsmodels, `anova_generic(..., use_var="unequal")`: the same test on group means, variances and sizes, here with `ν + 1` for the size.
