# Track record of a programme

`incr.program.record` reads the saved results of a programme's experiments and gives three numbers:
the average true effect of the experiments in the record, the forecast for the next similar
experiment, and what the launched experiments added up to. This note gives the formulas and says
what the code does at each step. It is for a maintainer who changes `increment/program/`.

## 1. What it answers

The record gives, on each scale (`lift` and `diff`), an average and a forecast. It gives one total.

- `average`: the mean true effect of the experiments included, these experiments and no others, each
  with equal weight. It does not estimate the effect of experiments the programme could run.
- The forecast (`next_lower`, `next_upper`, `chance_above_zero`): the true effect of the next
  experiment like these, a fresh draw from the fitted model.
- `shipped` (`total`, `lower`, `upper`): the sum of units times true difference over the launched
  experiments that are counted.

It reads saved results through `store.runs` and `store.load`, and nothing else. The table names each
experiment as it was saved (`experiment`). It may give `units`, the units that got the change in the
period reported, and `launched`. Without `launched`, an experiment counts as launched where its units
are above zero. `arm=` names the treatment arm where a result has several. `before=` reads each
experiment as last saved before that day.

## 2. One estimate per experiment

A saved result gives each scale one estimate `y`, its error variance `v`, and its degrees of freedom
`df`. There are two ways to get them.

**As estimated.** `diff` is the row's own difference with its own error. `lift` is `log(1 + lift)`
with the error `log_lift_se`.

**Plain.** `diff` is `treatment - control` with `v = se_c² + se_t²`. `lift` is
`log(treatment / control)` with `v = q_c + q_t`, where `q = (se / average)²` for an arm.

The plain reading applies in two cases:

- A row with looks. A look's interval is not an estimate with an error, so the record reads the arms.
- A covariate estimate where the smaller arm holds under 45% of the units (`UNEVEN = 0.45` in
  `increment/pool.py`). The pooled error of a covariate estimate leans when the arms are uneven.

The code applies the rules in this order.

1. A sample ratio mismatch: the experiment is left out (`sample_ratio_mismatch`).
2. A row with looks: if it has no point on either scale, its own reason is kept. A long-term metric
   is left out (`shared_index`). Otherwise the row is read plain.
3. Any other row: if the scale has no estimate, the row's own reason is kept where it has one, else
   `no_error_on_scale`. A long-term metric is left out (`shared_index`). A covariate with uneven arms
   is read plain. Otherwise the row is read as estimated.

On the uneven-covariate path, a plain read that cannot be made gives its own reason: `no_plain_estimate`
(an arm's average, error or count is missing, or an arm has under two units), `nonpositive_mean` (a lift's arm average is at or below
zero), or `no_error_on_scale` (the arms' errors give no usable variance). On a row with looks, the row's
own reason is kept only where it has no point on either scale; otherwise the plain read's reason is given.

**Degrees of freedom.** A row read as estimated has the row's own `df` on the scale it shows. On the
other scale it is Welch's, from the arms' errors and counts (for a lift, from the relative errors)
where the row has them, else the row's own `df`. A plain read, monitored or with uneven covariate
arms, takes Welch's `df` from the arms on both scales.

**The limit on a lift.** The lift is left out (`unreliable_lift`, and the difference is kept) where
the error of its logarithm is 0.5 or more, `sqrt(v) >= 0.5` (`UNRELIABLE = 0.5` in `compare.py`), or
where the arms' plain errors are that large, `sqrt(q_c + q_t) >= 0.5`. The same reason is given where
an arm's average is at or below zero and both arm errors are known. On the plain path, an arm at or
below zero gives `nonpositive_mean` instead.

The limit sits where the ranges begin to miss. A probe draws 400,000 sets of averages directly
(2,500 units an arm, a true lift of 5%, a covariate with R² of 0.9), with the slope known. It is a
probe, not a run of the package. Here `r` is the plain relative error of one arm's average. At equal
arms, `r = 0.354` is the point where `sqrt(q_c + q_t) = 0.5`.

| r | stated error of the log lift | its real spread | truth outside 1.96 stated errors |
|---|---|---|---|
| 0.05 | 0.022 | 0.022 | 5.1% |
| 0.20 | 0.087 | 0.091 | 6.0% |
| 0.354 (the limit) | 0.155 | 0.180 | 7.9% |
| 0.5 | 0.218 | 0.314 | 10.4% |
| 1.0 | 0.437 | 0.681 | 12.0% |

The rule rests on one derivation. An arm's average adjusted at the pooled mean of the covariate keeps
`1 - R² * (the other arm's share of the units)` of its plain variance, which is half of `R²` at even
arms. So each adjusted average stays nearly as noisy as the plain one, even when their difference is
precise.

## 3. The same metric everywhere

Results of one metric must share a definition before they are pooled. The record compares the kind,
the cap, the floor, a percentile's `q`, the band and the days.

A result gives its days from its metric where it has them. Otherwise a dated result gives `all`, and
a result from a warehouse gives the days in `provenance["measures"]`. Results whose days differ are
not compared on days.

The definition most results share is the one kept. A vote counts from each result that gives an
estimate on either scale. Where two definitions have equal votes, the one from the result made last
is kept. A result that measured the metric another way is left out (`other_definition`).

## 4. The average

**Differences.** With `K` experiments, `average = sum(y) / K`, and its error is `sqrt(sum v) / K`.
The degrees of freedom are Satterthwaite's: `(sum v)² / sum(v² / df)`. A row without `df` adds to
`sum v` and adds nothing to the denominator. If no row has `df`, the ends are Normal.

**Lifts.** The average of lifts is taken on the logarithm, so three corrections apply.

The first corrects each experiment that has arm errors:

`y = y - (q_c - q_t) / 2`

The mean of the logarithm of an average is below the logarithm of the mean by about `q / 2`
(Lajeunesse 2015, "Bias and correction for the log response ratio in ecological meta-analysis",
Ecology 96(8)). An experiment without arm errors keeps its `y` uncorrected, and the note
`lifts_uncorrected` names it.

The second widens the error:

`error = sqrt((mean v + V) / K)`, with `V = max(0, 2 Cov(y, q_t - q_c) + 1.5 mean(q_c² + q_t²))`

`V` and the covariance are over the experiments with arm errors. With one such experiment the
covariance is zero.

The third measures the lean that the correction leaves:

`S = |-(2/3) Cov(y, q_c + q_t) + (7/12) mean(q_c² - q_t²)| / error`

Three bands follow from `S`. At or below 0.05 the range is shown. Above 0.05 and up to 0.15 the range
is shown with the note `skewed_lifts`. Above 0.15 the range is withheld (`lifts_too_skewed`), and the
mean is still given.

What is derived and what is not: the Lajeunesse correction is from the paper. `V`, `S` and the
widened error are the formulas `averages.py` computes; this note does not derive them. The bands 0.05
and 0.15 are chosen, not derived. The ends of a lift average are Student's t on the Satterthwaite
degrees of freedom; from ten experiments on, where any had looks, they are Normal (section 6).

## 5. The model

The model is in `increment/program/effects.py`, and its module docstring states the idea. Each true
effect is Normal around a common mean. It comes from one of two groups: a narrow group with spread
`s`, or a wide group with spread `b >= s`. The wide group's share `p` is at most a half.

The priors have one scale, three times the median standard error of the experiments (`_A = 3.0`
in units of `median(se)`). No hyperparameter is set by hand. The hyperparameters are integrated on a
nested lattice, and each true effect is then a two-part Normal mixture. Where a part is narrower than
the lattice, the mixture is read from its characteristic function.

A line may hold at most 2,049 nodes (`_LINE_NODES`). The check is on a line's nodes plus
`2 * _LINE_REACH`. The code's comment says an ordinary programme's widest line is under 150 nodes,
and that past the limit the cost of laying the lines out grows with the square of their length, so
the fit is refused. `fit` raises `ArithmeticError`, and the record turns that into
`model_not_integrated`. Measured earlier, on pairs of experiments: errors 160 times apart fit, and
errors 480 times apart do not. These two results were not re-run for this note.

Three methods return results. `next_effect()` gives the chance the next effect is above zero, and
its ends. `average_with_monitored(flags)` gives the mean, its error and its ends, with the monitored
experiments entered by the model's estimate. `weighted_total(weights)` gives the total, its ends and
each experiment's effect.

The reference is `tests/program_effects.json`: three programmes integrated on a dense grid by other
code. `tests/test_program_effects.py` holds the model to them, within `abs=3e-4` for the chance above
zero, `abs=1e-3 * width` for the ends and the average, `rel=1e-3` for the total, and
`abs=3e-3 * width` for the total's ends, where `width` is the reference interval's width.

## 6. Experiments with looks

An experiment with looks is read plain (section 2), and its arms are the only input. The note
`monitored` names it on each scale.

Under ten experiments included on a scale (`FEW = 10`), the experiments enter the average as
measured. The model is still fitted, and it gives the forecast.

From ten on, the model is fitted to every included experiment. On lifts it is fitted to the
corrected values. The average is then `average_with_monitored`: a monitored experiment enters by the
model's estimate of its effect. `measured` keeps the plain mean for comparison. The ends are Normal,
the estimate ±1.96 error. On lifts, `V / K` is added to the variance, and the note
`monitored_corrected` names the experiments.

The threshold of ten is a design judgement, not a measurement: below about ten experiments, the
model's estimate leans on its prior.

## 7. Wins

A result is judged only where the metric has a direction. Among the experiments with an estimate on
a scale, the record counts:

- `wins`: the findings `better`;
- `losses`: the findings `worse`;
- `judged`: the findings `better`, `worse`, `no_worse` or `inconclusive`.

## 8. What the launched experiments added up to

An experiment is launched where the table says so. It is counted where it launched, its units are
above zero, and it has a difference.

- `total` is `weighted_total` of the same fitted model as the forecast, with the units of the counted
  experiments as weights. The total's ends are the model's ends.
- `corrected`, in the experiments table, is each counted experiment's effect from that model.
- `measured` is the sum of units times the plain difference.
- `days` is the one whole number of days that the included results give, where they give one and all
  agree. Otherwise it is missing.

The total assumes that effects add up without overlap, and that each unit is counted once over the
metric's window.

Three reasons can stand in for the total: `no_launches` (no launched experiment is counted),
`too_few_experiments` (fewer than two experiments on the scale), and `model_not_integrated`. On the
total, the last withholds `total`, `lower` and `upper` and still gives `measured`. On a scale's line
the average is the plain mean and `measured` is not given, unless the look-corrected average was
made. A failed forecast also leaves the next-experiment fields out. The line's reason does not withhold
the total: a fit that integrates goes on to the total even when its forecast or the look correction fails,
unless the total itself cannot be integrated.
Two notes name experiments that launched
but do not count: `launched_without_units` (no units, or none above zero) and `launched_left_out`
(units, but no difference).

## 9. Reasons and notes

A reason ends an experiment's estimate, or a line. A note names experiments and does not change a
number.

| Code | Where it appears | When |
|---|---|---|
| `no_row` | experiment reason | the result does not have exactly one whole-experiment row for this metric and arm (no segment, date or estimand). An encouragement design's rows carry an estimand, so they give this |
| `sample_ratio_mismatch` | experiment reason | the arms were not split as the design says |
| `shared_index` | experiment reason | a long-term metric: its error shares the index's weights |
| `other_definition` | experiment reason | the metric's kind, cap, floor, `q`, band or days differ from most results |
| `no_plain_estimate` | experiment reason | a plain read lacks an arm's average, arm error or count |
| `no_error_on_scale` | experiment reason | the result has no usable error on this scale |
| `no_run` | experiment reason | the store holds no run of the experiment, or none before the day asked |
| `unreliable_lift` | a lift's reason, given by `no_lift` | the lift's error is 0.5 or more, or an arm's average is at or below zero with known errors |
| `nonpositive_mean` | a lift's reason, given by `no_lift` | on the plain path, an arm's average is at or below zero |
| `monitored` | note, experiments | the experiment had looks and is read plain |
| `read_plain` | note, experiments | the smaller arm holds under 45% of the units, so it is read plain |
| `ratio_unchecked` | note, experiments | the sample ratio was not checked, so the split is taken as set |
| `small_arms` | note, experiments | one arm has fewer than 2,000 units |
| `few_experiments` | note, scales | fewer than ten experiments on the scale |
| `skewed_lifts` | note, experiments | the lean is above 0.05 and up to 0.15 |
| `monitored_corrected` | note, experiments | the scale's average is the model's estimate, with the looks corrected |
| `lifts_uncorrected` | note, experiments | the result keeps no arm errors, so its lift has no correction |
| `no_lift` | note, experiments | the difference has a value and the lift is withheld; the note gives each experiment's lift reason |
| `launched_without_units` | note, experiments | launched, with no units above zero |
| `launched_left_out` | note, experiments | launched with units, but with no difference to count |
| `too_few_experiments` | scale line, or the total | fewer than two experiments have an estimate on the scale |
| `lifts_too_skewed` | lift line | the lean is above 0.15; the range is withheld and the mean kept |
| `model_not_integrated` | scale line, or the total | the model could not be integrated; the average is the plain mean unless a look-corrected one was made |
| `no_launches` | the total | no launched experiment is counted |

The codes come from `increment/program/reading.py` (`REASONS`, `NOTES`) and
`increment/program/answers.py` (`NOTES`, and five codes of its own). `answers.REASONS` is
`reading.REASONS | reading.NOTES | answers.NOTES`, plus `no_run`, `too_few_experiments`,
`lifts_too_skewed`, `model_not_integrated` and `no_launches`. A lift can also carry the codes of
`increment/cells.py` (`REASONS`), such as `unreliable_lift` and `nonpositive_mean`.

**Refusals**, raised before any estimate when the table is read:

- `invalid_option`: a store that is not a store, a metric or an arm that is not text, a `launched`
  that is not true, false or missing, or a unit that is not a number (a boolean included).
- `out_of_range`: a unit that is negative or not finite.
- `unknown_column`: a table with no `experiment` column.
- `ambiguous_labels`: an experiment name that is missing or repeated.

## 10. How it combines

- Covariates: with even arms the row is read as estimated; with uneven arms it is read plain. The
  lift limit applies to both.
- Ratios: read by the same rules. The simulation does not cover ratios.
- Clusters: the record has no cluster rule. A clustered result is read like any other. Without arm
  errors its lift is not corrected (`lifts_uncorrected`), and read plain it gets `no_plain_estimate`.
  The simulation does not cover clusters.
- Segments: the record reads the row with no segment. A result whose rows all have a segment gives
  `no_row`.
- Looks: section 6. Monitored experiments are corrected only from ten on.
- Caps and floors: compared as part of the definition (`other_definition`).
- Percentiles and retention: read by the same rules, with `q` and the band compared. The simulation
  does not cover them.
- Long-term metrics: left out (`shared_index`). Encouragement designs: left out (`no_row`).
- Several arms: `arm=` names the treatment arm to read. Without it, a result with several treatment
  arms gives `no_row`.
- A warehouse: the record reads the same saved result. The days a warehouse measured over are in
  `provenance["measures"]`.

## 11. What was measured

The simulation is in [simulate_track_record.py at dd08cb804](https://github.com/kylejcaron/increment/blob/dd08cb804e25732dfe7bceab08fbb5e4f07c19ef/scripts/simulate_track_record.py).
It ran with seed 20261230 and 200 programmes a setting, at commit `d0a94356c`, each programme through
`incr.analyze`, `incr.Store` and `incr.program.record`.

Every experiment has 10,000 units. Values are lognormal with a standard deviation three times the
mean (mean 10, so a typical error of a lift is 0.06 at even arms and 0.10 at 9,000 : 1,000). True
lifts are "alike", Normal(0.005, 0.06), or "a few very large", Normal(0.005, 0.015) for 95% of
experiments and Normal(0.005, 0.48) for 5%. Launched: every experiment found `better`, with 20,000
units each. "With a covariate": a pre-period value correlated 0.7 on the log scale. "With looks":
30% of experiments were read at five looks and stopped at the first that concluded.

A range held when it contained the truth: for the average, the mean true effect of the experiments
included; for the next experiment, a fresh draw of a true effect; for the total, the sum of units
times true difference over the experiments counted. With 200 programmes, a share near 95% has a
standard error of about 1.5 points, so shares from 92% to 98% are consistent with 95%. The total's
share rests on fewer programmes (last column), since a programme without a launched experiment has
no total, so it is less precise. No call raised, and no range was withheld
except the total's for lack of a launch.

| Experiments | True effects | Arms | Average lift | Average difference | Next lift | Next difference | Total | Programmes with a total |
|---|---|---|---|---|---|---|---|---|
| 10 | alike | 5,000 : 5,000 | 94% | 94% | 98% | 98% | 95% | 121 |
| 10 | alike | 9,000 : 1,000 | 98% | 98% | 99% | 98% | 99% | 67 |
| 10 | a few very large | 5,000 : 5,000 | 94% | 96% | 96% | 96% | 89% | 83 |
| 10 | a few very large | 9,000 : 1,000 | 93% | 93% | 97% | 96% | 96% | 46 |
| 30 | alike | 5,000 : 5,000 | 92% | 92% | 97% | 97% | 97% | 192 |
| 30 | alike | 9,000 : 1,000 | 94% | 94% | 98% | 98% | 99% | 127 |
| 30 | a few very large | 5,000 : 5,000 | 96% | 96% | 98% | 98% | 94% | 159 |
| 30 | a few very large | 9,000 : 1,000 | 94% | 94% | 97% | 98% | 86% | 123 |
| 30 | alike | 5,000 : 5,000, with a covariate | 94% | 94% | 96% | 96% | 97% | 195 |
| 30 | alike | 5,000 : 5,000, with looks | 95% | 93% | 98% | 98% | 97% | 187 |
| 100 | alike | 5,000 : 5,000 | 94% | 94% | 93% | 92% | 97% | 200 |
| 100 | alike | 9,000 : 1,000 | 96% | 96% | 96% | 90% | 95% | 196 |
| 100 | a few very large | 5,000 : 5,000 | 94% | 93% | 94% | 94% | 98% | 200 |
| 100 | a few very large | 9,000 : 1,000 | 96% | 96% | 95% | 94% | 85% | 191 |

**Which way the ranges missed**

- The total, with a few very large effects: 85% (163 of 191), 86% (106 of 123) and 89% (74 of 83)
  in three of the six such settings; the other three gave 94%, 96% and 98%. At uneven arms the truth
  was above the range in 44 of the 45 misses. [INFERENCE: the model pulls a rare, very large winner
  towards the others, so the total understates. The cause was not tested.]
- The next difference at 100 experiments and uneven arms: 90.5%, with the truth above the range in all
  19 misses. Every such experiment carries the note `small_arms`.
- The note `skewed_lifts` was given in 3 to 23 of 200 programmes at uneven arms, and never at even
  arms. The reason `lifts_too_skewed` was never given.
- With looks, every programme had the note `monitored_corrected` (30 experiments, about 9 of them
  monitored).
- Time: 0.4 seconds a programme of 10 experiments, 0.9 of 30, and 2.2 of 100, analyses included.

**What was not measured.** Metrics other than a skewed mean. Ratios. Clustered users. Programmes
under ten experiments with looks. More than one treatment arm. The lift limit by the package's own
code: the probe drew averages directly (section 2).

## 12. Not carried

- An archive of experiments. The caller's table says which were launched.
- Traffic scaling of units. The caller says how many units each experiment had.
- Counts by team.
- An avoided loss for experiments that were not launched.
