# Track record of a programme

`incr.program.record` reads a programme's saved experiment results and gives an average true effect, a forecast for the next similar experiment, and the total that the launched experiments added up to. This note gives the formulas and what the code does at each step, for a maintainer of `increment/program/`.

## 1. What it answers

Each scale (`lift`, `diff`) gets an average and a forecast; there is one total.

- `average`: the mean true effect of the included experiments, with equal weights. For a lift it is `expm1(mean(log1p(lift)))`, the compound (geometric) average: the lift that, repeated once per experiment, multiplies up to the same change as the experiments' own lifts. It is below the ordinary mean when lifts vary widely. It does not estimate the effect of experiments the programme could run.
- `next_lower`, `next_upper`, `chance_above_zero`: the true effect of the next experiment like these, a fresh draw from the fitted model.
- `shipped` (`total`, `lower`, `upper`): units times true difference, summed over the counted launched experiments.

It reads saved results through `store.runs` and `store.load` only. The table names each experiment (`experiment`) and may give `units` and `launched`; without `launched`, an experiment counts as launched where its units are above zero. `arm=` names the treatment arm where a result has several. `before=` reads each experiment as last saved before that day. `to_frame()` and `estimates()` return a table in the library the experiments table came in: pandas for a pandas table.

Results are pooled by the metric's name. Each result's estimate of that metric is used as it is: the record does not compare its kind, cap, floor, quantile, band or days with the others', so a 7-day and a 28-day metric of one name are pooled without a word.

## 2. One estimate per experiment

A saved result gives each scale an estimate `y`, an error variance `v` and degrees of freedom `df`.

**As estimated.** `diff` is the row's own difference with its own error. `lift` is `log(1 + lift)` with error `log_lift_se`. A conversion test (method `exact`) with no `log_lift_se` takes `log` and `v` from its counts, `x` conversions and `n` units per arm:

```
log = log(x_t / n_t) - log(x_c / n_c)
v = 1/x_t - 1/n_t + 1/x_c - 1/n_c
```

A zero count gives no estimate.

**Plain.** `diff` is `treatment - control`, with `v = se_c² + se_t²`. `lift` is `log(treatment / control)`, with `v = q_c + q_t` and `q = (se / average)²` per arm. The plain reading applies to a row with looks, since a look's interval is not an estimate with an error, and to a covariate estimate whose smaller arm holds under 45% of the units (`UNEVEN = 0.45` in `increment/pool.py`). The same limit picks the pooled method for rows (`heterogeneity.md` §3); the record uses the same 45% limit, so both switch away from the covariate's error at the same share of units.

The code applies these rules in order:

1. An observational design leaves the experiment out on both scales (`not_randomized`); any design other than randomized or a switchback (an encouragement, an interleaving) does the same with `other_design`, since it measures another effect than giving the change to everyone and its difference is not averaged with ordinary experiments.
2. A sample ratio mismatch leaves the experiment out: `allocation_mismatch`, or `trigger_mismatch` where the sample ratio's reason is `triggered` (`mismatch_code` in `increment/sample_ratio.py`).
3. A row with looks: if it has no point on either scale, its own reason is kept. A long-term metric is left out (`shared_index`). Otherwise it is read plain.
4. Any other row: a scale with no estimate keeps its own reason where it has one, else `no_error_on_scale`. A long-term metric is left out (`shared_index`). A covariate with uneven arms is read plain; otherwise the row is read as estimated.

**Degrees of freedom.** A row read as estimated keeps its own `df` on the scale it shows. On the other scale it takes Welch's `df` from the arms' errors and counts (for a lift, from the relative errors) where it has them, else its own `df`. A plain read, monitored or with uneven covariate arms, takes Welch's `df` from the arms on both scales.

**The limit on a lift.** The lift is left out (`unreliable_lift`; the difference is kept) when any of these holds:

- the error of its logarithm is 0.5 or more, `sqrt(v) >= 0.5` (`UNRELIABLE = 0.5` in `compare.py`);
- the arms' plain errors are that large, `sqrt(q_c + q_t) >= 0.5`;
- an arm's average is at or below zero and both arm errors are known.

For a covariate row the second test binds, because the adjusted error is smaller. A lift with no value can carry the analysis's own reason: `zero_variance`, or `nonpositive_mean` for an ordinary mean with a control average below zero. On the plain path, an arm at or below zero gives `nonpositive_mean`.

A probe, not the package, draws 400,000 sets of averages directly (2,500 units an arm, a true lift of 5%, a covariate with R² of 0.9), with the slope known. Here `r` is one arm's plain relative error; at equal arms `r = 0.354` gives `sqrt(q_c + q_t) = 0.5`.

| r | stated error of the log lift | its real spread | truth outside 1.96 stated errors |
|---|---|---|---|
| 0.05 | 0.022 | 0.022 | 5.1% |
| 0.20 | 0.087 | 0.091 | 6.0% |
| 0.354 (the limit) | 0.155 | 0.180 | 7.9% |
| 0.5 | 0.218 | 0.314 | 10.4% |
| 1.0 | 0.437 | 0.681 | 12.0% |

The rule rests on one derivation. An arm's average adjusted at the pooled covariate mean keeps `1 - R² × (the other arm's share of the units)` of its plain variance: `1 - R²/2` at even arms, so at least half. The plain errors therefore still set the limit.

## 3. The average

**Differences.** With `K` experiments, `average = sum(y) / K` and its error is `sqrt(sum v) / K`. The degrees of freedom are Satterthwaite's, `(sum v)² / sum(v² / df)`. A row without `df` adds to `sum v` and to nothing in the denominator. If no row has `df`, the ends are Normal.

**Lifts.** The average is taken on the logarithm of `1 + lift`, so it is the compound average `expm1(mean(log1p(lift)))`, with one correction.

The correction is for each experiment that has arm errors:

`y = y - (q_c - q_t) / 2`

The mean of the logarithm of an average sits below the logarithm of the mean by about `q / 2` (Lajeunesse 2015, "Bias and correction for the log response ratio in ecological meta-analysis", Ecology 96(8)). An experiment without arm errors keeps its `y`.

The error is `sqrt(sum v) / K`, as for differences. The error is not widened for skew.

The ends of a lift average are Student's t on the Satterthwaite degrees of freedom.

## 4. The model

`increment/program/effects.py` states the idea in its module docstring. Each true effect is Normal around a common mean `mu`, drawn from a narrow group with spread `s` or a wide group with spread `b`, where `b > s`. The wide group's share `p` is at most a half. The priors are:

- `mu ~ Normal(0, a²)`;
- `(s, b)` has density proportional to two independent half-Normals with scale `a`, restricted to `b > s`;
- `p ~ Uniform(0, 1/2)`,

with `a = 3 * sqrt(median(se)² + tau2)`. `tau2` is the moment estimate of the variance between the true effects, from `pool.spread_of` (the same estimate as [heterogeneity](heterogeneity.md#2-is-there-a-difference-cochrans-q), section 2). It is zero where the estimates vary no more than their errors, and then `a = 3 * median(se)`. The scale follows the spread of the estimates, not their errors alone: with the errors alone, a programme of precise experiments that differ widely gets a forecast too narrow to hold the next effect. On simulated programmes (250 a setting, mixed errors), with a spread of ten errors and 3 to 12 experiments, the forecast's 95% range held the next effect 68% to 81% of the time before this change and 92% to 99% after it. Where effects vary by one error or less it held 95% to 100% of the time, at a cost of up to 23% in width. The factor 3 is chosen, not derived.

The hyperparameters are integrated on a grid over `(mu, s, b - s, p)`. Axes `s` and `b - s` are Gauss and Legendre's rule in a transformed variable: centre plus scale times `sinh(t)`, with zero as the centre and the smallest standard error as scale. `mu` uses the same transform, with the precision-weighted mean and its standard error as centre and scale in the first pass only; after each pass its centre moves to the density's top. `p` uses Gauss and Legendre's rule directly, with no transform. The sinh spacing is fine near the centre and wide far off. Ten narrowing passes fit a coarse grid of `(13, 9, 9, 9)` nodes, keep each axis's range where the density is within 12 (log) of its top, and shrink the box to that range, keeping one node beyond it on each side. The last grid is `(24, 12, 12, 12)` on the shrunk box.

Given the hyperparameters, each true effect is a two-part Normal mixture with a closed-form mean and variance. Each node's posterior share weights those. `mu` is summarised by its mean and variance at each node of the other three axes. The next effect's ends are the quantiles of the mixture over all nodes. The total's point is the weighted sum of the effects, and given the hyperparameters the total is taken as Normal with the variance of that sum; its ends are the quantiles of that Normal mixed over the grid.

Measured against the dense grid's three reference programmes (`tests/program_effects.json`): next ends within 0.07% of the width, chance above zero within 0.13 points, total's point within 0.01% of the width, total's ends within 13%. Measured before this change against the exact integration it replaced, on 3,800 simulated programmes: next ends within 0.3% of the width at the 95th percentile and 2.4% at worst; the total's point within 0.1% and 1.2%; the total's ends within 12% at the 95th percentile and 29% at worst. `fit` raises `ArithmeticError` when the density is not a number anywhere on the grid or an end of the next effect cannot be bracketed; the record then gives `model_not_integrated`. If only the total's numbers are not finite, the total is left out and the forecast stays. The reference, `tests/program_effects.json`, holds three programmes integrated on a dense grid by other code, checked within the tolerances of `tests/test_program_effects.py`. One fit of the model alone takes a median 0.08 s on programmes of 2 to 25 experiments, and 3.3 s at 400 experiments.

## 5. Experiments with looks

An experiment with looks is read plain (section 2) and enters every average as measured, whatever the count. The note `monitored` names it on each scale it is in.

A scale with fewer than ten included experiments (`FEW = 10`) also gets the note `few_experiments`. Ten is a design judgement, not a measurement.

The model is fitted to every included experiment (on lifts, to the values after the lean correction). It gives the forecast and the total, and does not change an average.

## 6. Wins

A result is judged only where the metric has a direction. Among the experiments with an estimate on a scale, the record counts `wins` (findings `better`), `losses` (`worse`) and `judged` (`better`, `worse`, `no_worse` or `inconclusive`).

## 7. What the launched experiments added up to

An experiment counts where it launched, its units are above zero, and it has a difference.

- `total` is the fitted model's total, with the counted units as weights; its ends are the model's ends.
- `corrected`, in the experiments table, is each counted experiment's effect from that model.
- `measured` is the sum of units times the measured difference.

The total assumes effects add without overlap and that each unit is counted once over the metric's window. On a scale's line the average is as section 3 gives it: for a lift, the compound average. A failed fit leaves out the next-experiment fields and the total. `launched_without_units` and `launched_left_out` name launched experiments that do not count.

## 8. Reasons and notes

A reason ends an experiment's estimate or a line; a note names experiments and changes no number.

Section 2 says which reason each rule gives an experiment, and [the guide](../../guides/track-record.md#which-experiments-count) lists every reason and note with its meaning. A line or the total has one of three reasons: `too_few_experiments`, fewer than two experiments with an estimate on the scale; `none_counted`, no launched experiment counted; `model_not_integrated`, as in section 4, which takes the forecast, the total and each `corrected` with it and leaves the averages, the counts and `measured`.

**Refusals**, each raised by `record` with its code, in the order the call makes them. Before the store is read: `invalid_option` for a `store` with no `runs` and `load`, and for a `before` that is not a day or a moment. Then the table: `invalid_option` for an `experiments` that is not a polars, pandas or pyarrow table, or has two columns of one name; `unknown_column` for no `experiment` column; `ambiguous_labels` for a missing or repeated name; `invalid_option` for a unit that is not a number (a boolean included); `out_of_range` for a unit that is negative or not finite; `invalid_option` for a `launched` that is not true, false or missing. The table refusals name the experiments at fault, five at most. After the results are read, and only when at least one was read: `unknown_metric` when none declares the metric; `invalid_option` for an `arm` that is not a name or that no result has as a treatment arm.

## 9. How it combines

- Covariates: even arms are read as estimated; uneven arms plain. The lift limit applies to both.
- Ratios: the same rules as an ordinary mean.
- Clusters: no cluster rule. A clustered result has no lift on the log scale (no `log_lift_se`), so its lift is left out (`no_error_on_scale`) and its difference counts alone.
- Switchbacks: a switchback has a difference and no lift on the log scale, so its lift is left out (`no_error_on_scale`) and its difference counts alone. Its `units` in the total are the windows, not the users.
- Segments: the row with no segment is read; a result whose rows all have a segment gives `no_row`.
- Looks: read plain and entered as measured (section 5), noted `monitored`.
- Caps, floors and retention: read like any other metric, and pooled without a check that they match (section 1).
- Percentiles: a percentile has a lift with its log-scale error and no difference, so its lift is averaged and it never counts in the total.
- Long-term metrics (`shared_index`) are left out.
- Observational designs are left out (`not_randomized`), and encouragement and interleaved designs (`other_design`), before any other rule.
- Several arms: `arm=` names the treatment arm; without it, several treatment arms give `no_row`.
- A warehouse: the same saved result, read like any other.

## 10. What was measured

The simulation is [simulate_track_record.py at d7195c0da](https://github.com/kylejcaron/increment/blob/d7195c0daa7050d120b92cfd0e27b944ebb48f5d/scripts/simulate_track_record.py). It ran with seed 20261230 and 200 programmes a setting, 19 settings in all, each through `incr.analyze`, `incr.Store` and `incr.program.record`, at package commit `abf8a31aa`. The commits after it change no number.

Experiments have 10,000 units unless a row says otherwise; "2,000 to 50,000 units" draws each size evenly on the log scale. Values are lognormal with a standard deviation three times the mean, so a typical lift error is 0.06 at even arms and 0.10 at 9,000 : 1,000. True lifts are "alike", Normal(0.005, 0.06), or "a few very large", Normal(0.005, 0.015) for 95% of experiments and Normal(0.005, 0.48) for 5%, redrawn where at or below -0.9. Launched experiments all found `better`, with 20,000 units each. "With a covariate": a pre-period value correlated 0.7 on the log scale. "With looks": 30% of experiments were read at five looks and stopped at the first that concluded.

A range held when it contained the truth: for the average difference, the mean true difference of the included experiments; for the average lift, `expm1(mean(log1p(lift)))` of their true lifts; for the next experiment, a fresh draw of a true effect; for the total, units times true difference summed over the counted experiments. With 200 programmes, a share near 95% is known to about 1.5 points either way. The total's share is over fewer programmes (last column), since a programme without a launched experiment has no total. No call raised, and no range was withheld except the total's. The simulation does not cover other metrics (conversions, ratios, percentiles, retention, means that are not skewed), clustered users, or several treatment arms. The rule that leaves out a lift too noisy to report left out 7 of the 134,000 simulated experiments, too few to measure it; it rests on a probe that draws averages directly (section 2).

Share of programmes whose range held, and in brackets in how many the truth was above the range and in how many below:

| Experiments | True effects | Arms | Average lift | Average difference | Next lift | Next difference | Total | Programmes with a total |
|---|---|---|---|---|---|---|---|---|
| 5 | alike | 5,000 : 5,000 | 91.5% (10, 7) | 91.5% (10, 7) | 99.5% (0, 1) | 99.5% (0, 1) | 94.3% (0, 4) | 70 |
| 5 | alike | 9,000 : 1,000 | 95.5% (7, 2) | 96.0% (6, 2) | 100.0% (0, 0) | 100.0% (0, 0) | 97.1% (0, 1) | 34 |
| 5 | a few very large | 5,000 : 5,000 | 96.0% (6, 2) | 96.5% (6, 1) | 96.5% (5, 2) | 96.0% (6, 2) | 90.9% (1, 4) | 55 |
| 5 | alike | 5,000 : 5,000, with looks | 93.0% (6, 8) | 93.5% (5, 8) | 100.0% (0, 0) | 99.5% (1, 0) | 95.6% (0, 3) | 68 |
| 10 | alike | 5,000 : 5,000 | 94.0% (4, 8) | 94.0% (4, 8) | 98.0% (1, 3) | 98.0% (2, 2) | 95.9% (0, 5) | 121 |
| 10 | alike | 9,000 : 1,000 | 97.0% (3, 3) | 97.5% (2, 3) | 99.0% (1, 1) | 98.5% (2, 1) | 98.5% (0, 1) | 67 |
| 10 | a few very large | 5,000 : 5,000 | 94.5% (6, 5) | 95.5% (4, 5) | 95.5% (4, 5) | 95.5% (4, 5) | 89.2% (4, 5) | 83 |
| 10 | a few very large | 9,000 : 1,000 | 93.0% (9, 5) | 93.0% (9, 5) | 97.0% (2, 4) | 96.0% (4, 4) | 97.8% (1, 0) | 46 |
| 30 | alike | 5,000 : 5,000 | 91.0% (10, 8) | 91.5% (10, 7) | 97.0% (0, 6) | 97.0% (1, 5) | 96.4% (3, 4) | 192 |
| 30 | alike | 9,000 : 1,000 | 93.0% (9, 5) | 94.0% (8, 4) | 98.0% (3, 1) | 97.5% (4, 1) | 100.0% (0, 0) | 127 |
| 30 | a few very large | 5,000 : 5,000 | 95.5% (3, 6) | 95.5% (4, 5) | 98.0% (1, 3) | 98.0% (1, 3) | 94.3% (5, 4) | 159 |
| 30 | a few very large | 9,000 : 1,000 | 93.0% (8, 6) | 93.5% (8, 5) | 97.0% (2, 4) | 97.5% (3, 2) | 87.0% (16, 0) | 123 |
| 30 | alike | 5,000 : 5,000, with a covariate | 94.0% (3, 9) | 94.0% (3, 9) | 96.5% (3, 4) | 95.5% (5, 4) | 96.9% (3, 3) | 195 |
| 30 | alike | 5,000 : 5,000, with looks | 94.0% (5, 7) | 95.0% (5, 5) | 97.5% (3, 2) | 97.5% (4, 1) | 97.3% (0, 5) | 187 |
| 30 | alike | even, 2,000 to 50,000 units an experiment | 95.0% (2, 8) | 96.0% (1, 7) | 95.5% (2, 7) | 95.5% (4, 5) | 98.5% (0, 3) | 198 |
| 100 | alike | 5,000 : 5,000 | 93.5% (6, 7) | 94.0% (5, 7) | 93.0% (6, 8) | 93.0% (7, 7) | 97.0% (2, 4) | 200 |
| 100 | alike | 9,000 : 1,000 | 94.5% (8, 3) | 95.5% (7, 2) | 96.5% (7, 0) | 90.5% (19, 0) | 94.4% (11, 0) | 196 |
| 100 | a few very large | 5,000 : 5,000 | 94.0% (4, 8) | 93.0% (4, 10) | 94.0% (5, 7) | 94.0% (5, 7) | 97.5% (4, 1) | 200 |
| 100 | a few very large | 9,000 : 1,000 | 95.0% (6, 4) | 95.5% (6, 3) | 95.0% (4, 6) | 95.0% (4, 6) | 85.3% (28, 0) | 191 |

Settings taken together, with the share of ranges that held:

| Settings | Average lift | Average difference | Next lift | Next difference | Total |
|---|---|---|---|---|---|
| effects alike (12 settings) | 93.8% | 94.4% | 97.5% | 96.8% | 96.9% |
| a few very large (7 settings) | 94.4% | 94.6% | 96.1% | 96.0% | 91.5% |
| arms of 9,000 : 1,000 (7 settings) | 94.4% | 95.0% | 97.5% | 96.4% | 92.6% |
| with looks (2 settings) | 93.5% | 94.3% | 98.8% | 98.5% | 96.9% |
| all 19 | 94.1% | 94.5% | 97.0% | 96.5% | 95.0% |

At uneven arms (9,000 : 1,000) the total's misses lie almost all above the range: with a few very large effects, 45 above and none below over three settings; with effects alike, 11 above and 2 below over four. A likely cause, not tested, is that the model pulls a rare, very large winner towards the others, so the total understates.

Notes over the 3,800 programmes: `small_arms` in 1,610 (every programme with uneven or mixed arms), `few_experiments` in 800 (the settings of five experiments), `monitored` in 366 and `no_lift` in 7. `model_not_integrated` in none. Programmes with no launched experiment, and so no total, were 130 to 166 of 200 at five experiments, 79 to 154 at ten, 2 to 77 at 30 and 0 to 9 at 100.

On a loaded machine, a programme took, analyses included, 0.2 to 0.7 s at five experiments (median 0.26), 0.3 to 1.5 s at ten (0.45), 1.0 to 3.7 s at thirty (1.5) and 2.3 to 7.0 s at a hundred (3.3).

The lift limit was checked with the probe in section 2, which draws averages directly, not through the package's own code.

## 11. Not carried

- An archive of experiments. The caller's table says which were launched.
- Traffic scaling of units. The caller says how many units each experiment had.
- Counts by team.
- An avoided loss for experiments that were not launched.
- A correction for an experiment stopped at a look. Its estimate enters as measured; with looks, the averages held 93.0% to 95.0%.
- A widening of an average lift's error for skew, and a note for skewed arms.
- A check that results measured a metric the same way before they are pooled.
- An exact distribution for the total's sum. Given the hyperparameters, its ends are Normal, as in section 4.
