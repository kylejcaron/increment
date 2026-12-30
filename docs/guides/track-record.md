# Track record

A track record answers three questions about a programme's past experiments: how much they moved the metric on average, what to expect of the next one, and what the launched changes added up to. `incr.program.record` answers all three from results saved with `incr.Store`. The average counts each experiment once, with equal weight. The forecast and the total come from a model, as the sections below explain.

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

Next is a table of the experiments. `units` says how many units each change reached, and it is empty for a change that did not ship. Without a `launched` column, an experiment with units is launched. A `launched` column can also name a launched experiment without units, and that is then noted. `checkout 13` has no saved run.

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
average_lower and average_upper are a 95% range
lift: the next experiment's true effect is above zero with a chance of 68%, and lies between -7.2% and +12.2% with a chance of 95%
diff: the next experiment's true effect is above zero with a chance of 68%, and lies between -1.54 and +2.38 with a chance of 95%
shipped: units times each launched experiment's modelled difference add up to +184,000 in all, with a 95% range between +153,000 and +215,000; units times measured difference add up to +189,000; 5 of 5 launched experiments are counted
left out: the store holds no run of this experiment, or none before the day asked: 'checkout 13'
```

## What each line says

The record has one line per scale. `lift` is the relative change: `0.0277` is about 2.8% more revenue per user. `diff` is the change in the metric's own units, here dollars per user.

`average` is the mean effect of the experiments that were read, with equal weight, and losses included. For lifts it is a compound average: the lift that, repeated once per experiment, multiplies up to the same change as the experiments' own lifts. It lies below the ordinary mean of the lifts when they vary widely. `average_lower` and `average_upper` are a 95% range for the true average: for lifts the compound average of the true lifts, for differences their plain mean.

`wins` counts the experiments whose finding is `better`, and `losses` those whose finding is `worse`. Only an experiment whose metric has a direction (`better=`) is judged, and `judged` counts those. The others have findings `higher`, `lower` or `inconclusive`, and count in none of the three. Here six experiments won, one lost, and twelve were judged. The other five were `inconclusive`.

The forecast reads: the next experiment's effect is above zero with a chance of 68%, and is expected between -7.2% and +12.2%. The chance and the range come from a model fitted to these experiments. The model takes most changes to do little and a few to do a lot, and pulls each measured effect towards the others, more when the measurement is noisy. The two ends are a 95% range for the next experiment's true effect.

Each scale is a `RecordLine` in `record.lines`. `measured` holds the plain mean beside a corrected one, and `reason` says why a number is missing, such as `too_few_experiments`.

## Which experiments count

`record.to_frame()` gives the reason where an experiment has no estimate at all.

| What happened | Does it count? | The reason or note you will see |
|---|---|---|
| No saved run, or none before `before=` | No | `no_run` |
| The arms were not split as planned | No | `allocation_mismatch` |
| A long-term metric, whose experiments share the error of the index's weights | No | `shared_index` |
| No single row for this metric and arm | No | `no_row` |
| The metric was measured another way: kind, cap, floor, q, band or days differ | No | `other_definition` |
| The result keeps no arm averages, arm errors or counts, or an arm has under two units | No | `no_plain_estimate` |
| The result has no error on this scale | No | `no_error_on_scale` |
| The result's own row has no estimate | No | the result's own reason |
| The sample ratio was not checked | Yes, taken as planned | note `ratio_unchecked` |
| The experiment had looks | Yes: under ten experiments on a scale by its arms' plain averages, from ten on by the model's estimate, or by the plain averages if the model cannot be integrated | note `monitored` or `monitored_corrected` |
| A covariate, and the smaller arm under 45% of the units | Yes, read by its arms' plain averages and errors | note `read_plain` |
| One arm has under 2,000 units | Yes | note `small_arms` |
| A lift too noisy to report | Yes, on its difference alone | note `no_lift`, reason `unreliable_lift` or `nonpositive_mean` |

The last two lines of `to_frame()` show `checkout 13`'s reason, `no_run`:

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

A look is a check of the results before the experiment ends. An experiment stopped at a look that happened to show a good result measures high, so the plain average of such experiments runs high too. Under ten experiments on a scale, nothing corrects that: the experiment enters as measured, the note `monitored` says so, and `few_experiments` says the average is noisy. From ten on, it enters by the model's estimate, with the note `monitored_corrected`, and `measured` holds the plain mean beside it. In the simulation, five experiments with looks, with alike effects and even arms, had an average difference whose range held 93.5% of the time, against 95% stated.

## Lifts

Each lift first loses the small lean that a ratio of two noisy averages has, and the lean is larger when the arms are uneven. A lift is left out, and the experiment then counts on its difference alone, in two cases:

- its standard error on the log scale is 0.5 or more, or its arms' plain averages are too noisy for one. The note is `no_lift`, with the reason `unreliable_lift`.
- its own result gives a reason, such as `nonpositive_mean` (an arm's plain average at or below zero) or `zero_variance`. The note is `no_lift`, with that reason.

Two notes concern lifts. `skewed_lifts` says the lean may make a range of the average lift hold less often than stated. `lifts_uncorrected` says the result kept no arm errors, so its lift has no correction for the lean. When the lean is larger still, the average lift has no range, and the lift line gives the reason `lifts_too_skewed`.

## What the launched experiments added up to

`launched` says whether the change shipped, and `units` is how many units it reached in the period you report. A launched experiment with no units adds nothing to the total, and the note `launched_without_units` says so. One with units but no difference adds nothing either, and the note `launched_left_out` says so.

```python
record.shipped
```

```text
Shipped(total=183862.8165557371, lower=153144.93006935733, upper=214604.11005111257, measured=188685.18117422407, launched=5, counted=5, days=None, reason=None)
```

`record.shipped` has these fields:

- `total`: the model's sum of units times each experiment's effect, with `lower` and `upper` as its 95% range. The model weighs each experiment by its units. Here the total is below `measured`. Launches are usually picked for doing well, so their measured effects run high, and the model allows for that, which can put the total below the plain sum.
- `measured`: the plain sum of units times the measured difference. Use it to check `total` against your own count.
- `launched` and `counted`: how many changes shipped, and how many have units and a difference.
- `days`: the days of outcome each unit's effect covers, where the results say them. It is empty here, because the metric has no `days=`. Results that measured another window are left out as `other_definition`.
- `reason`: why there is no total. `measured` and the counts are still given, except with `no_launches`, which gives only `launched`.

Count units yourself: for 40,000 new users a week over 13 weeks, `units = 40_000 * 13`.

## As of a day

`before=` reads each experiment's latest run saved before that day. The example asks for 1 January 2000, before any run was saved, so no experiment is included:

```python
as_of = incr.program.record(store, table, "revenue", before="2000-01-01")
as_of.lines[0].included
```

```text
0
```

## One effect over runs of the same change

Use this when several experiments tested the same change. `record.estimates()` gives one row for each experiment with an estimate, leaving out monitored experiments. `incr.heterogeneity.test` asks whether they share one effect:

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

The twelve experiments of the example are different changes, so the test finds that their effects differ. Its range is wider than the average's, because it allows for how much the effects vary.

## How often the ranges hold

We simulated 19 settings, 200 programmes at each, through `incr.analyze`, `incr.Store` and `incr.program.record`. The metric was heavily skewed: its values had a standard deviation three times their mean. Each experiment had 10,000 units unless its setting says otherwise. In most settings the true effects were alike; in the "a few very large" settings, 5% of experiments had effects drawn from a much wider spread. The settings varied the number of experiments (5, 10, 30 or 100), the arms (even, or 9,000 to 1,000), sizes from 2,000 to 50,000 units, looks, and a covariate. The [method note](https://github.com/kylejcaron/increment/blob/main/docs/development/methods/program.md#11-what-was-measured) gives the full settings.

Not simulated: other metrics (conversions, ratios, percentiles, retention, means that are not skewed), clustered users, and several treatment arms. The rule that leaves out a lift too noisy to report left out 7 of the 134,000 simulated experiments, too few to measure it; it rests on a probe that draws averages directly (method note, section 2).

A range held when it contained the truth. In the twelve settings where effects were alike, the average's range held 91.5% to 97.5% of the time, the forecast's 90.5% to 100%, and the total's 94.3% to 99.2%, against 95% stated. With a few very large effects, the total's range held 85.3% to 97.5%, and below 90% in four settings: 85.3%, 86.2%, 87.3% and 89.2%.

The lowest range for a next difference was in one setting: 100 experiments, 9,000 to 1,000 arms, with effects alike. It held 90.5%, and all 19 of its misses lay above the range. The range for the next lift held 96.5% in that setting. With the same arms and a few very large effects, the next difference held 94.5%, with misses on both sides.

At uneven arms with a few very large effects, the truth lay above the total's range in 46 of the 47 misses over the 10, 30 and 100 experiment settings. With even arms the misses fell on both sides. A likely cause, not tested, is that the model pulls a rare, very large winner towards the others, so the total understates it.

## What the record cannot do

The forecast and the total come from a model fitted to the experiments, so read them with care when there are few. When the model cannot be fitted to the precision it needs, the forecast and the total are missing, with the reason `model_not_integrated`, and the plain average and its range stay. A forecast that fails alone leaves the total. The limits of the record are in [the limitations](../limitations.md#track-record).
