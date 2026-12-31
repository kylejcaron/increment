# Track record of a programme

`incr.program.record` reads a programme's saved experiment results and gives an average true effect, a forecast for the next similar experiment, and the total that the launched experiments added up to. This note gives the formulas and what the code does at each step, for a maintainer of `increment/program/`.

## 1. What it answers

Each scale (`lift`, `diff`) gets an average and a forecast; there is one total.

- `average`: the mean true effect of the included experiments, with equal weights. For a lift it is `expm1(mean(log1p(lift)))`, the compound (geometric) average: the lift that, repeated once per experiment, multiplies up to the same change as the experiments' own lifts. It is below the ordinary mean when lifts vary widely. It does not estimate the effect of experiments the programme could run.
- `next_lower`, `next_upper`, `chance_above_zero`: the true effect of the next experiment like these, a fresh draw from the fitted model.
- `shipped` (`total`, `lower`, `upper`): units times true difference, summed over the counted launched experiments.

It reads saved results through `store.runs` and `store.load` only. The table names each experiment (`experiment`) and may give `units` and `launched`; without `launched`, an experiment counts as launched where its units are above zero. `arm=` names the treatment arm where a result has several. `before=` reads each experiment as last saved before that day. `to_frame()` and `estimates()` return a table in the library the experiments table came in: pandas for a pandas table.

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

1. An observational design leaves the experiment out on both scales (`not_randomized`).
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

## 3. The same metric everywhere

Pooled results must share one definition: the kind, the cap, the floor, a percentile's `q`, the band and the days. `definition["days"]` is the metric's `days` where it has one; otherwise `all` for a dated result; otherwise the window that every measured column of a warehouse metric shares, which may be a count, `all`, or a band `(first, after)`. Where the window is not the same for every column, the result has no `days`. A result without `days` is not compared on it; one whose known days differ from the kept value is left out.

A warehouse result also keeps, for each measured column, its kind and its window in `provenance["measures"]`: a count of days (`all` for no end), a band `(first, after)`, or the days before exposure. These are compared column by column, in the metric's order: a total of 7 days is not averaged with a daily average of 7 days, and a ratio whose denominator counts 3 days is not averaged with one counting 7. A column with no saved entry is unknown and is not compared. The days are kept only where every measured column says the same.

Each result with an estimate on either scale votes field by field. The value most results share is kept; a tie goes to the result made last. A result that measured the metric another way is left out (`other_definition`).

## 4. The average

**Differences.** With `K` experiments, `average = sum(y) / K` and its error is `sqrt(sum v) / K`. The degrees of freedom are Satterthwaite's, `(sum v)² / sum(v² / df)`. A row without `df` adds to `sum v` and to nothing in the denominator. If no row has `df`, the ends are Normal.

**Lifts.** The average is taken on the logarithm of `1 + lift`, so it is the compound average `expm1(mean(log1p(lift)))`, with three corrections.

The first corrects each experiment that has arm errors:

`y = y - (q_c - q_t) / 2`

The mean of the logarithm of an average sits below the logarithm of the mean by about `q / 2` (Lajeunesse 2015, "Bias and correction for the log response ratio in ecological meta-analysis", Ecology 96(8)). An experiment without arm errors keeps its `y`, and `lifts_uncorrected` names it.

The second widens the error:

`error = sqrt((mean v + V) / K)`, with `V = max(0, 2 Cov(y, q_t - q_c) + 1.5 mean(q_c² + q_t²))`

`V` and the covariance run over the experiments with arm errors; with one such experiment the covariance is zero.

The third measures the lean the correction leaves:

`S = |-(2/3) Cov(y, q_c + q_t) + (7/12) mean(q_c² - q_t²)| / error`

At or below 0.05 the range is shown. Above 0.05 up to 0.15 it is shown with `skewed_lifts`. Above 0.15 the range is withheld (`lifts_too_skewed`) and the mean is still given.

The lean and the excess variance come from a second-order expansion. For one arm, `q` is the relative variance of its average and `k` its third moment over its mean cubed:

```
E log(average) = log(mean) - q/2 + k/3 - 3q²/4
E q̂ = q - 2k + 3q²
Cov(log(average), q̂) = k - 2q²
```

The lean per arm is `-2k/3 + 3q²/4`, and the variance beyond `q̂` is `2k - 5q²/2`. Substituting `k = Cov + 2q²` gives `-(2/3) Cov - (7/12) q²` and `2 Cov + (3/2) q²`.

Because `y = log(treatment average) - log(control average)` and the arms are independent, `Cov(y, q_t) = Cov(log t, q_t)` and `Cov(y, q_c) = -Cov(log c, q_c)`; so `k_t - k_c = Cov(y, q_c + q_t) + 2(q_t² - q_c²)`, which gives `S`'s lean `-(2/3) Cov(y, q_c + q_t) + (7/12)(q_c² - q_t²)`, and `k_t + k_c = Cov(y, q_t - q_c) + 2(q_c² + q_t²)`, which gives `V = 2 Cov(y, q_t - q_c) + 1.5 (q_c² + q_t²)`, each averaged over the experiments.

Replacing `k` by the covariances across experiments gives `S` and `V` as `averages.py` computes them. The expansion assumes that true lifts are unrelated to the `q`s. Here `y` is the corrected log lift, the value `averages.py` passes to `excess` and `leftover`; `q` must come from the same averages as `y`, so the derivation does not cover an experiment estimated with a covariate, whose `q` is of the plain averages. The Lajeunesse correction is from the paper; the bands 0.05 and 0.15 are chosen, not derived.

The ends of a lift average are Student's t on the Satterthwaite degrees of freedom.

## 5. The model

`increment/program/effects.py` states the idea in its module docstring. Each true effect is Normal around a common mean `mu`, drawn from a narrow group with spread `s` or a wide group with spread `b`, where `b > s`. The wide group's share `p` is at most a half. The priors are:

- `mu ~ Normal(0, (3 × median se)²)`;
- `(s, b)` has density proportional to two independent half-Normals with scale `3 × median se`, restricted to `b > s`;
- `p ~ Uniform(0, 1/2)`.

The scale follows the experiments' precision, `a = 3 * median(se)`, and the factor 3 is chosen, not derived.

The hyperparameters are integrated on a grid over `(mu, s, b - s, p)`. Axes `s` and `b - s` are Gauss and Legendre's rule in a transformed variable: centre plus scale times `sinh(t)`, with zero as the centre and the smallest standard error as scale. `mu` uses the same transform, with the precision-weighted mean and its standard error as centre and scale in the first pass only; after each pass its centre moves to the density's top. `p` uses Gauss and Legendre's rule directly, with no transform. The sinh spacing is fine near the centre and wide far off. Ten narrowing passes fit a coarse grid of `(13, 9, 9, 9)` nodes, keep each axis's range where the density is within 12 (log) of its top, and shrink the box to that range, keeping one node beyond it on each side. The last grid is `(24, 12, 12, 12)` on the shrunk box.

Given the hyperparameters, each true effect is a two-part Normal mixture with a closed-form mean and variance. Each node's posterior share weights those. `mu` is summarised by its mean and variance over the grid. The next effect's ends are the quantiles of the mixture over all nodes. The total's point is the weighted sum of the effects, and given the hyperparameters the total is taken as Normal with the variance of that sum; its ends are the quantiles of that Normal mixed over the grid.

Measured against the dense grid's three reference programmes (`tests/program_effects.json`): next ends within 0.07% of the width, chance above zero within 0.13 points, total's point within 0.01% of the width, total's ends within 13%. Measured against the exact integration this replaced, on 3,800 simulated programmes: next ends within 0.3% of the width at the 95th percentile and 2.4% at worst; the total's point within 0.1% and 1.2%; the total's ends within 12% and 29%. `fit` raises `ArithmeticError` when the density is not a number anywhere on the grid or an end of the next effect cannot be bracketed; the record then gives `model_not_integrated`. If only the total's numbers are not finite, the total is left out and the forecast stays. The reference, `tests/program_effects.json`, holds three programmes integrated on a dense grid by other code, checked within the tolerances of `tests/test_program_effects.py`.

## 6. Experiments with looks

An experiment with looks is read plain (section 2) and enters every average as measured, whatever the count. The note `monitored` names it on each scale it is in.

A scale with fewer than ten included experiments (`FEW = 10`) also gets the note `few_experiments`. Ten is a design judgement, not a measurement.

The model is fitted to every included experiment (on lifts, to the corrected values). It gives the forecast and the total, and does not change an average.

## 7. Wins

A result is judged only where the metric has a direction. Among the experiments with an estimate on a scale, the record counts `wins` (findings `better`), `losses` (`worse`) and `judged` (`better`, `worse`, `no_worse` or `inconclusive`).

## 8. What the launched experiments added up to

An experiment counts where it launched, its units are above zero, and it has a difference.

- `total` is the fitted model's total, with the counted units as weights; its ends are the model's ends.
- `corrected`, in the experiments table, is each counted experiment's effect from that model.
- `measured` is the sum of units times the plain difference.
- `days` is `definition["days"]` (section 3) where the included results agree on one whole number of days; a band or `all` is not shown there, and otherwise it is missing.

The total assumes effects add without overlap and that each unit is counted once over the metric's window. On a scale's line the average is the plain mean. A failed fit leaves out the next-experiment fields and the total. `launched_without_units` and `launched_left_out` name launched experiments that do not count.

## 9. Reasons and notes

A reason ends an experiment's estimate or a line; a note names experiments and changes no number.

| Code | Where | When |
|---|---|---|
| `no_row` | experiment | no single whole-experiment row for this metric and arm (no segment, date or estimand). The usual causes: several arms with no `arm=`, or a metric name that is not declared. Encouragement designs give this, since their rows carry an estimand |
| `allocation_mismatch` | experiment | the arm sizes do not fit the planned shares |
| `trigger_mismatch` | experiment | all users fit the planned shares, and those the trigger picked do not |
| `shared_index` | experiment | a long-term metric: its error shares the index's weights |
| `other_definition` | experiment | kind, cap, floor, `q`, band, days, or a warehouse column's kind or window differ from most results |
| `not_randomized` | experiment | units chose their arm (an observational design), so nothing is read |
| `no_plain_estimate` | experiment | a plain read lacks an arm's average, error or count, or an arm has under two units |
| `no_error_on_scale` | experiment | no usable error on this scale |
| `no_run` | experiment | no run in the store, or none before the day asked |
| `unreliable_lift` | lift (`no_lift`) | log error 0.5 or more; the arms' plain errors that large; or an arm's average at or below zero with known errors |
| `nonpositive_mean` | lift | on the plain path, an arm's average at or below zero; or the analysis's reason for a lift with no value |
| `zero_variance` | lift | the analysis's reason for a lift with no value: an arm's values are all the same |
| `monitored` | note | had looks, read plain and entered as measured |
| `read_plain` | note | with a covariate, and the smaller arm under 45% of the units |
| `ratio_unchecked` | note | sample ratio not checked; split taken as set |
| `small_arms` | note | one arm under 2,000 units |
| `few_experiments` | note, scale | fewer than ten experiments on the scale |
| `skewed_lifts` | note | lean above 0.05, up to 0.15 |
| `lifts_uncorrected` | note | no arm errors, so no lift correction |
| `no_lift` | note | difference has a value, lift withheld; the note gives its reason |
| `launched_without_units` | note | launched; no units above zero |
| `launched_left_out` | note | launched with units; no difference |
| `too_few_experiments` | scale or total | fewer than two experiments have an estimate on the scale |
| `lifts_too_skewed` | lift line | lean above 0.15; range withheld, mean kept |
| `model_not_integrated` | scale or total | the model could not be integrated: the forecast and the total are left out, and the plain average and its range stay. Where only the total cannot be made, the total alone is left out. `total`, `lower`, `upper` and each `corrected` go with it; averages, counts and `measured` stay |
| `no_launches` | total | no launched experiment counted |

**Refusals**, each raised by `record` with its code, in the order the call makes them. Before any experiment is read: `invalid_option` for a `store` with no `runs` and `load`, for a `before` that is not a day or a moment (checked by the rule the store uses), for a `metric` that is not text, and for an `arm` that is not a name. Then for the table: `invalid_option` for an `experiments` that is not a polars, pandas or pyarrow table, or that has two columns with one name; `unknown_column` for no `experiment` column; `ambiguous_labels` for an experiment name that is missing or repeated; `invalid_option` for a unit that is not a number (a boolean included); `out_of_range` for a unit that is negative or not finite; `invalid_option` for a `launched` that is not true, false or missing. After the results are read: `unknown_metric`, naming the declared metrics, when at least one result was read and none declares the metric. It is not raised when no result was read. Then `invalid_option` for an `arm` that no result read has as a treatment arm, naming the arms the results have, when at least one result was read and `arm` is given; an arm some results have is not refused.

## 10. How it combines

- Covariates: even arms are read as estimated; uneven arms plain. The lift limit applies to both.
- Ratios: the same rules, with each measured column compared.
- Clusters: no cluster rule. Without arm errors the lift is not corrected (`lifts_uncorrected`); read plain, it gets `no_plain_estimate`.
- Segments: the row with no segment is read; a result whose rows all have a segment gives `no_row`.
- Looks: read plain and entered as measured (section 6), noted `monitored`.
- Caps and floors: part of the definition (`other_definition`). Percentiles and retention: the same rules, with `q` and the band compared.
- Long-term metrics (`shared_index`) and encouragement designs (`no_row`) are left out.
- Observational designs are left out (`not_randomized`) before any other rule.
- Several arms: `arm=` names the treatment arm; without it, several treatment arms give `no_row`.
- A warehouse: the same saved result; its measured days are in `provenance["measures"]`.

## 11. What was measured

The Next and Total columns below were measured under the exact integration that the grid replaced; section 5 gives how far the grid moves those numbers. They were not re-run on the grid.

The simulation is [simulate_track_record.py at d7195c0da](https://github.com/kylejcaron/increment/blob/d7195c0daa7050d120b92cfd0e27b944ebb48f5d/scripts/simulate_track_record.py). It ran with seed 20261230 and 200 programmes a setting, each through `incr.analyze`, `incr.Store` and `incr.program.record`: the first fourteen settings at package commit `d0a94356c`, the five added at `6eb5060ac`. No package code changed between them. The rows with looks were run under the look correction that the record applied from ten experiments on, before it was removed (section 6). They describe that method. The plain averages with looks at ten or more experiments have not been simulated since.

Experiments have 10,000 units unless a row says otherwise; "2,000 to 50,000 units" draws each size evenly on the log scale. Values are lognormal with a standard deviation three times the mean, so a typical lift error is 0.06 at even arms and 0.10 at 9,000 : 1,000. True lifts are "alike", Normal(0.005, 0.06), or "a few very large", Normal(0.005, 0.015) for 95% of experiments and Normal(0.005, 0.48) for 5%, redrawn where at or below -0.9. Launched experiments all found `better`, with 20,000 units each. "With a covariate": a pre-period value correlated 0.7 on the log scale. "With looks": 30% of experiments were read at five looks and stopped at the first that concluded.

A range held when it contained the truth: for the average difference, the mean true difference of the included experiments; for the average lift, `expm1(mean(log1p(lift)))` of their true lifts; for the next experiment, a fresh draw of a true effect; for the total, units times true difference summed over the counted experiments. With 200 programmes, a share near 95% is known to about 1.5 points either way. The total's share is over fewer programmes (last column), since a programme without a launched experiment has no total. No call raised, and no range was withheld except the total's. The simulation does not cover other metrics (conversions, ratios, percentiles, retention, means that are not skewed), clustered users, or several treatment arms. The rule that leaves out a lift too noisy to report left out 7 of the 134,000 simulated experiments, too few to measure it; it rests on a probe that draws averages directly (section 2).

Share of programmes whose range held:

| Experiments | True effects | Arms | Average lift | Average difference | Next lift | Next difference | Total | Programmes with a total |
|---|---|---|---|---|---|---|---|---|
| 5 | alike | 5,000 : 5,000 | 92.0% | 91.5% | 99.5% | 99.5% | 94.3% | 70 |
| 5 | alike | 9,000 : 1,000 | 96.0% | 96.0% | 100.0% | 100.0% | 97.1% | 34 |
| 5 | a few very large | 5,000 : 5,000 | 96.0% | 96.5% | 96.5% | 96.0% | 87.3% | 55 |
| 5 | alike | 5,000 : 5,000, with looks | 93.5% | 93.5% | 100.0% | 99.5% | 95.6% | 68 |
| 10 | alike | 5,000 : 5,000 | 94.0% | 94.0% | 98.0% | 98.0% | 95.0% | 121 |
| 10 | alike | 9,000 : 1,000 | 97.5% | 97.5% | 99.0% | 98.5% | 98.5% | 67 |
| 10 | a few very large | 5,000 : 5,000 | 94.5% | 95.5% | 95.5% | 96.0% | 89.2% | 83 |
| 10 | a few very large | 9,000 : 1,000 | 93.0% | 93.0% | 97.0% | 96.0% | 95.7% | 46 |
| 30 | alike | 5,000 : 5,000 | 92.0% | 91.5% | 97.0% | 97.0% | 97.4% | 192 |
| 30 | alike | 9,000 : 1,000 | 93.5% | 94.0% | 98.0% | 97.5% | 99.2% | 127 |
| 30 | a few very large | 5,000 : 5,000 | 96.0% | 95.5% | 98.0% | 98.0% | 93.7% | 159 |
| 30 | a few very large | 9,000 : 1,000 | 94.0% | 93.5% | 97.0% | 97.5% | 86.2% | 123 |
| 30 | alike | 5,000 : 5,000, with a covariate | 94.5% | 94.0% | 96.5% | 95.5% | 96.9% | 195 |
| 30 | alike | 5,000 : 5,000, with looks | 95.0% | 93.0% | 97.5% | 97.5% | 97.3% | 187 |
| 30 | alike | even, 2,000 to 50,000 units an experiment | 95.5% | 96.0% | 95.5% | 95.5% | 98.5% | 198 |
| 100 | alike | 5,000 : 5,000 | 94.5% | 94.0% | 93.0% | 92.5% | 97.0% | 200 |
| 100 | alike | 9,000 : 1,000 | 96.0% | 95.5% | 96.5% | 90.5% | 95.4% | 196 |
| 100 | a few very large | 5,000 : 5,000 | 94.5% | 93.0% | 94.0% | 94.0% | 97.5% | 200 |
| 100 | a few very large | 9,000 : 1,000 | 95.5% | 95.5% | 95.0% | 94.5% | 85.3% | 191 |

Programmes whose truth was above or below the range:

| Experiments | True effects | Arms | Average lift | Average difference | Next lift | Next difference | Total |
|---|---|---|---|---|---|---|---|
| 5 | alike | 5,000 : 5,000 | 9 above, 7 below | 10 above, 7 below | 0 above, 1 below | 0 above, 1 below | 0 above, 4 below |
| 5 | alike | 9,000 : 1,000 | 6 above, 2 below | 6 above, 2 below | 0 above, 0 below | 0 above, 0 below | 0 above, 1 below |
| 5 | a few very large | 5,000 : 5,000 | 6 above, 2 below | 6 above, 1 below | 5 above, 2 below | 6 above, 2 below | 1 above, 6 below |
| 5 | alike | 5,000 : 5,000, with looks | 6 above, 7 below | 5 above, 8 below | 0 above, 0 below | 1 above, 0 below | 0 above, 3 below |
| 10 | alike | 5,000 : 5,000 | 4 above, 8 below | 4 above, 8 below | 1 above, 3 below | 2 above, 2 below | 0 above, 6 below |
| 10 | alike | 9,000 : 1,000 | 2 above, 3 below | 2 above, 3 below | 1 above, 1 below | 2 above, 1 below | 0 above, 1 below |
| 10 | a few very large | 5,000 : 5,000 | 6 above, 5 below | 4 above, 5 below | 4 above, 5 below | 4 above, 4 below | 4 above, 5 below |
| 10 | a few very large | 9,000 : 1,000 | 9 above, 5 below | 9 above, 5 below | 2 above, 4 below | 4 above, 4 below | 2 above, 0 below |
| 30 | alike | 5,000 : 5,000 | 9 above, 7 below | 10 above, 7 below | 0 above, 6 below | 1 above, 5 below | 1 above, 4 below |
| 30 | alike | 9,000 : 1,000 | 9 above, 4 below | 8 above, 4 below | 3 above, 1 below | 4 above, 1 below | 0 above, 1 below |
| 30 | a few very large | 5,000 : 5,000 | 3 above, 5 below | 4 above, 5 below | 1 above, 3 below | 1 above, 3 below | 6 above, 4 below |
| 30 | a few very large | 9,000 : 1,000 | 8 above, 4 below | 8 above, 5 below | 2 above, 4 below | 3 above, 2 below | 16 above, 1 below |
| 30 | alike | 5,000 : 5,000, with a covariate | 3 above, 8 below | 3 above, 9 below | 3 above, 4 below | 5 above, 4 below | 2 above, 4 below |
| 30 | alike | 5,000 : 5,000, with looks | 3 above, 7 below | 6 above, 8 below | 3 above, 2 below | 4 above, 1 below | 0 above, 5 below |
| 30 | alike | even, 2,000 to 50,000 units an experiment | 2 above, 7 below | 1 above, 7 below | 2 above, 7 below | 4 above, 5 below | 0 above, 3 below |
| 100 | alike | 5,000 : 5,000 | 4 above, 7 below | 5 above, 7 below | 6 above, 8 below | 7 above, 8 below | 2 above, 4 below |
| 100 | alike | 9,000 : 1,000 | 6 above, 2 below | 7 above, 2 below | 7 above, 0 below | 19 above, 0 below | 9 above, 0 below |
| 100 | a few very large | 5,000 : 5,000 | 4 above, 7 below | 4 above, 10 below | 5 above, 7 below | 5 above, 7 below | 4 above, 1 below |
| 100 | a few very large | 9,000 : 1,000 | 6 above, 3 below | 6 above, 3 below | 4 above, 6 below | 5 above, 6 below | 28 above, 0 below |

**Which way the ranges missed**

- The total, with a few very large effects, ranged from 85.3% to 97.5% over seven settings and was below 90% in four: 5 experiments at 5,000 : 5,000 (87.3%), 10 at 5,000 : 5,000 (89.2%), 30 at 9,000 : 1,000 (86.2%) and 100 at 9,000 : 1,000 (85.3%).
- At uneven arms (9,000 : 1,000) with a few very large effects, at 10, 30 and 100 experiments, the truth was above the total's range in 46 of the 47 misses. With even arms the misses fell on both sides. A likely cause, not tested, is that the model pulls a rare, very large winner towards the others, so the total understates.
- The next difference at 100 experiments and uneven arms, with alike effects, was 90.5%; the truth was above the range in all 19 misses.
- Averages held 91.5% to 97.5% on differences and 92.0% to 97.5% on lifts, and next experiments 90.5% to 100%, across the eleven settings with alike effects. The 30-experiment setting with looks is left out: it was measured under the old rule, and its values lie within these ranges too.
- With looks, every programme at 30 experiments carried a look correction when these rows were measured; the record now enters looks as measured (section 6).

Reasons and notes: every programme with uneven arms carried `small_arms`; `skewed_lifts` appeared in 1 to 23 of 200 programmes at uneven arms and in one mixed-size programme; `lifts_too_skewed` never. Programmes with no launched experiment, and so no total, were 130 to 166 of 200 at five experiments, 79 to 154 at ten, and 0 to 77 at 30 and 100. A programme took 0.3 to 2.3 seconds, analyses included.

The lift limit was checked with the probe in section 2, which draws averages directly, not through the package's own code.

## 12. Not carried

- An archive of experiments. The caller's table says which were launched.
- Traffic scaling of units. The caller says how many units each experiment had.
- Counts by team.
- An avoided loss for experiments that were not launched.
