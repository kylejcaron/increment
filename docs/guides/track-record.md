# Track record

A track record answers three questions about a programme's past experiments: how much they moved the metric on average, what to expect of the next one, and what the launched changes added up to. `incr.program.record` answers all three from results you already saved with `incr.Store`. Each experiment counts once, with equal weight.

## A complete example

The example first simulates twelve small experiments and saves each one. The simulation is scaffolding only: in your work the results come from your own tests.

```python
import numpy as np
import polars as pl
import increment as incr

rng = np.random.default_rng(3)
store = incr.Store("results/")
names = [f"checkout {number:02d}" for number in range(1, 13)]
for name in names:
    variant = np.repeat(["control", "treatment"], 2_000)
    effect = rng.normal(0.5, 1.0)  # the true effect of the change, which the analysis never sees
    revenue = rng.normal(20, 6, 4_000) + effect * (variant == "treatment")
    users = pl.DataFrame({"user_id": np.arange(4_000), "variant": variant, "revenue": revenue})
    result = incr.analyze(
        users,
        arm="variant",
        control="control",
        unit="user_id",
        design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
        metrics=[incr.mean("revenue", better="higher")],
    )
    _ = store.save(result, name)
```

Next is a table of the experiments. `units` says how many units each change reached, and it is empty for a change that did not ship. Without a `launched` column, an experiment with units is launched. A `launched` column of true and false can say it instead, and then a launched experiment without units is named in a note. `checkout 13` is in the table, but it has no saved run.

```python
launched_units = {
    "checkout 01": 40_000,
    "checkout 03": 25_000,
    "checkout 05": 60_000,
    "checkout 08": 30_000,
    "checkout 11": 15_000,
}
experiments = names + ["checkout 13"]
table = pl.DataFrame(
    {"experiment": experiments, "units": [launched_units.get(name) for name in experiments]}
)
record = incr.program.record(store, table, "revenue")
record
```

```text
metric 'revenue': 12 of 13 experiments on lift and 12 of 13 experiments on diff

scale  average  average_lower  average_upper  wins  losses  judged
lift   0.0277   0.0223         0.0331         6     1       12
diff   0.5820   0.4752         0.6889         6     1       12
lift: the next experiment's effect is above zero with a chance of 68%, and is expected between -7.2% and +12.2%
diff: the next experiment's effect is above zero with a chance of 68%, and is expected between -1.54 and +2.38
shipped: the launched experiments added +184,000 in all, between +153,000 and +215,000; the plain sum is +189,000, with 5 of 5 launched experiments counted
```

## What each line says

The record has one line per scale. `lift` is the relative change: `0.0277` is about 2.8% more revenue per user. `diff` is the change in the metric's own units, here dollars per user.

`average` is the mean effect of the experiments that were read, with equal weight for each. Losses are included. `average_lower` and `average_upper` are a 95% range for the mean true effect of these experiments. It is not a forecast of the next one.

`wins` counts the experiments whose finding is `better`, and `losses` those whose finding is `worse`. Only an experiment whose saved metric has a direction (`better=`) is judged, and `judged` counts those. An experiment whose metric has no direction counts in none of the three. Its findings are `higher`, `lower` or `inconclusive`, and they are not wins or losses. Here six experiments won, one lost, and twelve were judged. The other five were `no_worse` or `inconclusive`.

The forecast reads: the next experiment's effect is above zero with a chance of 68%, and is expected between -7.2% and +12.2%. The chance comes from the model fitted to these experiments. The two ends are a 95% range for the next experiment's true effect.

Each scale is a `RecordLine` in `record.lines`. `measured` is the plain mean, set only when some experiments with looks were corrected. `reason` says why a number is missing, such as `too_few_experiments`.

## Which experiments count

The table lists what can happen to an experiment. `record.to_frame()` gives the reason where an experiment has no estimate at all.

| What happened | Does it count? | The reason or note you will see |
|---|---|---|
| No saved run, or none before `before=` | No | `no_run` |
| The arms were not split as planned | No | `sample_ratio_mismatch` |
| A long-term metric, whose experiments share the error of the index's weights | No | `shared_index` |
| No single row for this metric and arm | No | `no_row` |
| The metric was measured another way: kind, cap, floor, q, band or days differ | No | `other_definition` |
| The result keeps no arm averages, arm errors or counts, or an arm has under two units | No | `no_plain_estimate` |
| The result has no error on this scale | No | `no_error_on_scale` |
| The result's own row has no estimate | No | the result's own reason |
| The sample ratio was not checked | Yes, taken as planned | note `ratio_unchecked` |
| The experiment had looks | Yes, read by its arms' plain averages | note `monitored` or `monitored_corrected` |
| A covariate, and the smaller arm under 45% of the units | Yes, read by its arms' plain averages and errors | note `read_plain` |
| One arm has under 2,000 units | Yes | note `small_arms` |
| A lift too noisy to report | Yes, on its difference alone | note `no_lift`, reason `unreliable_lift` or `nonpositive_mean` |

`checkout 13` has no saved run, so its reason is `no_run`. The last two lines of `to_frame()` show it:

```python
record.to_frame().tail(2)
```

```text
shape: (2, 12)
┌─────────────┬──────────┬──────────┬──────────┬───┬──────────┬───────┬───────────┬────────┐
│ experiment  ┆ diff     ┆ diff_se  ┆ lift     ┆ … ┆ launched ┆ units ┆ corrected ┆ reason │
│ ---         ┆ ---      ┆ ---      ┆ ---      ┆   ┆ ---      ┆ ---   ┆ ---       ┆ ---    │
│ str         ┆ f64      ┆ f64      ┆ f64      ┆   ┆ bool     ┆ f64   ┆ f64       ┆ str    │
╞═════════════╪══════════╪══════════╪══════════╪═══╪══════════╪═══════╪═══════════╪════════╡
│ checkout 12 ┆ 0.903272 ┆ 0.188743 ┆ 0.045509 ┆ … ┆ false    ┆ null  ┆ null      ┆ null   │
│ checkout 13 ┆ null     ┆ null     ┆ null     ┆ … ┆ false    ┆ null  ┆ null      ┆ no_run │
└─────────────┴──────────┴──────────┴──────────┴───┴──────────┴───────┴───────────┴────────┘
```

## Experiments with looks

A look is a check of the results before the experiment ends. With fewer than ten experiments on a scale, an experiment with looks enters as measured. The note `monitored` says so, and `few_experiments` says the average is noisy. From ten on, it enters by the model's estimate instead, with the note `monitored_corrected`, and `measured` holds the plain mean beside it.

## Lifts

Lifts are averaged on the scale of their logarithm. Each lift first loses the small lean that a ratio of two noisy averages has, and the lean is larger when the arms are uneven.

A lift is left out when the standard error of its logarithm is 0.5 or more on that scale. It is also left out when its arms' plain averages are that noisy, or when an arm's plain average is at or below zero. The experiment then counts on its difference alone. The note `no_lift` names those experiments. Their reason is `unreliable_lift`, or `nonpositive_mean` when an arm's plain average is at or below zero. Three more notes concern lifts. `skewed_lifts` says the lean is large enough that a range of the average lift may hold less often than stated. `lifts_uncorrected` says the result kept no arm errors, so its lift has no correction for the lean. When the lean is larger still, no range is given for the average lift, and the lift line gives the reason `lifts_too_skewed`.

## What the launched experiments added up to

`launched` says whether the change shipped, and `units` is how many units it reached in the period you report. A launched experiment with no units adds nothing to the total, and the note `launched_without_units` says so. A launched experiment with units but no difference adds nothing either, and the note `launched_left_out` says so.

```python
record.shipped
```

```text
Shipped(total=183862.8165557371, lower=153144.93006935733, upper=214604.11005111257, measured=188685.18117422407, launched=5, counted=5, days=None, reason=None)
```

`record.shipped` has these fields:

- `total`: the model's sum of units times each experiment's effect, with `lower` and `upper` as its 95% range. Here it is below `measured`, because the launched experiments were chosen for doing well, so their measured effects run high, and the model allows for that.
- `measured`: the plain sum of units times the measured difference. Use it to check `total` against your own count.
- `launched` and `counted`: how many changes shipped, and how many of them have units and a difference.
- `days`: the number of days of outcome each unit's effect covers, where the saved results say one. It is the one number the included results say, and a result that does not say its days does not change it. It is empty here, because the metric has no `days=`. Experiments that measured another window were already left out as `other_definition`.
- `reason`: why there is no total, such as `no_launches`. When the total is missing for want of experiments or of the model, `measured` and the counts are still given.

How many units a change reached is yours to count: the users who got it in the period you report. For 40,000 new users a week over 13 weeks, `units = 40_000 * 13`.

## As of a day

`before=` reads each experiment's latest run saved before that day. The record can look back to any day, but it cannot see a run saved after that day. The example asks for 1 January 2000, before any run was saved, so no experiment is included:

```python
as_of = incr.program.record(store, table, "revenue", before="2000-01-01")
as_of.lines[0].included
```

```text
0
```

## One effect over runs of the same change

Use this when several experiments tested the same change, and you want the one effect they share and whether they do share one. `record.estimates()` gives one row for each experiment that has an estimate. Its columns are `experiment`, `diff`, `diff_se`, `lift`, `log_lift_se`, `n_control`, `n_treatment` and `control`. It leaves out monitored experiments and those with no estimate, so `checkout 13` is not in it. Pass the table to `incr.heterogeneity.test` to ask whether the experiments share one effect:

```python
incr.heterogeneity.test(record.estimates())
```

```text
all: the effect differs between experiments (p = 4.04e-70 on lift and 1.18e-72 on diff)

metric  arm   scale  segments  finding  p_value   spread  pooled  pooled_lower  pooled_upper
null    null  lift   12        differs  4.04e-70  0.0523  0.0278  -0.0058       0.0625
null    null  diff   12        differs  1.18e-72  1.0796  0.5820  -0.1105       1.2745

...
```

The twelve experiments of the example are different changes, so the test finds that their effects differ. The record counts each experiment once and assumes nothing about how effects vary. Here the averages agree, but the test's range is wider, because it allows for how much the effects vary.

## How often the ranges hold

The simulation ran 200 programmes at each of 14 settings, through `incr.analyze`, `incr.Store` and `incr.program.record`. Each experiment had 10,000 units. Its true effect was either alike across experiments, or in the "a few very large" settings drawn from a much wider spread for 5% of experiments. The [method note](https://github.com/kylejcaron/increment/blob/main/docs/development/methods/program.md#11-what-was-measured) gives the full settings and counts.

A range held when it contained the truth. The average's range held 92% to 98% of the time, and the forecast's 90.5% to 99%, against 95% stated. The total's range held 95% to 99% when effects were alike. With a few very large effects it held 85% to 98%. At uneven arms, almost all of its misses lay above the range: the model pulls a rare, very large winner towards the others, so the total understates it.

## What the record cannot do

The forecast and the total come from a model fitted to the experiments, so read them with care when there are few. When the model cannot be integrated to the precision it needs, the forecast and the total are missing, with the reason `model_not_integrated`, and the plain average and its range stay. The total sums units times each launched experiment's effect, so it assumes the launched changes add up. A lift is also left out when its arms are too noisy to give one, as the section on lifts says.
