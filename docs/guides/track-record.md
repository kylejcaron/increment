# Track record

A track record answers three questions about a programme's past experiments: how much they moved the metric on average, what the next one is likely to do, and what the launched changes added up to. `incr.program.record` answers them from results saved with `incr.Store`. This guide shows how to run it and read it.

## What you need

- **A store.** The folder your results were saved to with `store.save(result, name)`, opened as `incr.Store("results/")`. Each name is one experiment.
- **A table with one row per experiment.** It needs an `experiment` column, whose values are the names given to `store.save`. Optional: `launched`, true for a launched experiment, and `units`, how many units the launch reached. Without `launched`, an experiment counts as launched when `units` is above zero.
- **The metric's name**, the same in every result. A name that no result has is refused, and the message lists the names there are.
- **`arm=`**, when results have several treatment arms. Without it, such a result has no single row and is left out.
- **One name per experiment.** The record reads each name's latest run and counts each name once. A second save under the same name keeps both runs in the store; the record reads the later one and does not count the earlier. A second run of one change needs a name of its own, such as `free shipping, run 2`, and then counts as an experiment of its own, so three runs of one change weigh three times in its average, its forecast and its counts.
- **`before=`**, for the record as of a day. See [As of a day](#as-of-a-day).

## A complete example

The example simulates twelve experiments and saves each one. Three are runs of the same change, so the last section can combine them. The simulation stands in for your results.

```python
import numpy as np
import polars as pl
import increment as incr

rng = np.random.default_rng(3)
store = incr.Store("results/")
effects = {f"checkout {number:02d}": rng.normal(0.5, 1.0) for number in range(1, 10)}
shipping = rng.normal(0.5, 1.0)  # one change, saved three times
effects |= {f"free shipping, run {number}": shipping for number in range(1, 4)}
shipped_names = {"checkout 01", "checkout 03", "checkout 05", "checkout 08", "free shipping, run 3"}
for name, effect in effects.items():
    variant = np.repeat(["control", "treatment"], 2_000)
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
    run = store.save(result, name, decided="shipped to everyone" if name in shipped_names else None)
```

Build the table from the store. The first line gives each experiment once, with its latest run. The second sets `launched` from the decision: here a decision that begins with `shipped` is a launch. That rule is your team's own, because `decided` is free text. The rest adds `units` from your records, and one table entry, `checkout 10`, that was never saved.

```python
table = (
    store.runs()
    .unique("experiment", keep="last", maintain_order=True)
    .select("experiment", "decided")
)
table = table.select(
    "experiment", launched=pl.col("decided").str.starts_with("shipped").fill_null(False)
)
units = {
    "checkout 01": 40_000,
    "checkout 03": 25_000,
    "checkout 05": 60_000,
    "checkout 08": 30_000,
    "free shipping, run 3": 15_000,
}
table = table.with_columns(
    units=pl.col("experiment").replace_strict(units, default=None, return_dtype=pl.Float64)
)
table = pl.concat([table, pl.DataFrame({"experiment": ["checkout 10"]})], how="diagonal")
table.tail(2)
```

```text
shape: (2, 3)
┌──────────────────────┬──────────┬─────────┐
│ experiment           ┆ launched ┆ units   │
│ ---                  ┆ ---      ┆ ---     │
│ str                  ┆ bool     ┆ f64     │
╞══════════════════════╪══════════╪═════════╡
│ free shipping, run 3 ┆ true     ┆ 15000.0 │
│ checkout 10          ┆ null     ┆ null    │
└──────────────────────┴──────────┴─────────┘
```

Record the programme:

```python
record = incr.program.record(store, table, "revenue")
record
```

```text
metric 'revenue': 12 of 13 experiments on lift and 12 of 13 experiments on diff

scale  average  average_lower  average_upper  wins  losses  judged
lift   0.0426   0.0372         0.0481         5     3       12
diff   0.9465   0.8396         1.0534         5     3       12
average_lower and average_upper are a 95% range
lift: the next experiment's true effect is above zero with a chance of 65%, and lies between -11.5% and +17.6% with a chance of 95%
diff: the next experiment's true effect is above zero with a chance of 65%, and lies between -2.55 and +3.4 with a chance of 95%
shipped: units times each launched experiment's modelled difference add up to +204,000 in all, with a 95% range between +173,000 and +234,000; units times measured difference add up to +206,000; 5 of 5 launched experiments are counted
left out: the store holds no run of this experiment, or none before the day asked: 'checkout 10'
```

[What each line says](#what-each-line-says) takes the lines in the order they print.

## What each line says

**The first line** gives how many experiments are included, of how many. An experiment is included on a scale when it has an estimate there. Here 12 of 13 are included on each scale.

**The table** has one row per scale. A lift is a fraction: `0.0426` is 4.3%. The average is a compound average, the mean of the log lifts turned back into a lift. It is the lift that, repeated once per experiment, multiplies up to the same change as the experiments' own lifts. It lies below the ordinary mean of the lifts when they vary widely. The average is the mean effect of these experiments, losses included, not a forecast of the next one. The `diff` scale is in the metric's own unit. Here the metric is revenue per user, so `0.9465` is 95 cents. Each average's two ends are a 95% range. `wins` counts `better` findings, `losses` counts `worse`, and `judged` counts the included experiments with a finding. A finding counts only for a metric with a `better=` direction; for any other metric all three are 0. "No losses" does not mean nothing hurt. An experiment that measured below zero without a `worse` finding is not a loss.

**The forecast** gives the chance that the next experiment's true effect is above zero, and a range that holds it with a chance of 95%. It forecasts the effect the change really has, not what the next experiment will measure. That measurement scatters more than this range, because each experiment's own noise sits on top. The forecast comes from a model that takes most changes to do little and a few to do a lot, and pulls each measured effect towards the others, more when the measurement is noisy. With few experiments the forecast is a rough guide.

**The shipped line** multiplies each launched experiment's effect by its units and adds them up. The first figure uses the model's estimate for each launch, with its 95% range. The second is the plain sum of each launch's own measured difference. A large gap means the model moved some launches' figures. Here the total is in dollars, because revenue per user times users is dollars. An experiment is counted when it is launched and has units.

**The `left out` line** names table entries with no usable run. Here that is `checkout 10`. Save its result, or remove its row. The line names at most five experiments.

**The notes** come last. The example has none. A smaller record prints one:

```python
small = incr.program.record(store, table.head(6), "revenue")
small
```

```text
metric 'revenue': 6 of 6 experiments on lift and 6 of 6 experiments on diff

scale  average  average_lower  average_upper  wins  losses  judged
lift   0.0132   0.0056         0.0208         2     1       6
diff   0.3108   0.1598         0.4619         2     1       6
average_lower and average_upper are a 95% range
lift: the next experiment's true effect is above zero with a chance of 62%, and lies between -8.8% and +11.6% with a chance of 95%
diff: the next experiment's true effect is above zero with a chance of 62%, and lies between -1.84 and +2.24 with a chance of 95%
shipped: units times each launched experiment's modelled difference add up to +135,000 in all, with a 95% range between +107,000 and +162,000; units times measured difference add up to +139,000; 3 of 3 launched experiments are counted
note: there are fewer than ten experiments, so the average is noisy: 'checkout 01', 'checkout 02', 'checkout 03', 'checkout 04', 'checkout 05' and 1 more
```

`few_experiments` means fewer than ten experiments on a scale, so the average is noisy. It appears with or without looks. Each note has a `code`, and the experiments it names are in `details["experiments"]`:

```python
[(note.code, note.details["experiments"]) for note in small.notes]
```

```text
[('few_experiments', ['checkout 01', 'checkout 02', 'checkout 03', 'checkout 04', 'checkout 05', 'checkout 06'])]
```

**Where the codes are.** `record.lines` holds the printed lines as data. `record.to_frame()` gives one row per experiment, with twelve columns: `experiment`, `diff`, `diff_se`, `lift`, `log_lift_se`, `finding`, `monitored`, `plain`, `launched`, `units`, `corrected` and `reason`. `diff` is the experiment's own measured difference. `plain` is true when the figures were read from the arms' plain averages. `corrected` is the model's effect for a counted launch, the figure the total adds up. `reason` says why an experiment has no estimate on either scale.

```python
record.to_frame().filter(pl.col("launched")).select("experiment", "diff", "corrected")
```

```text
shape: (5, 3)
┌──────────────────────┬──────────┬───────────┐
│ experiment           ┆ diff     ┆ corrected │
│ ---                  ┆ ---      ┆ ---       │
│ str                  ┆ f64      ┆ f64       │
╞══════════════════════╪══════════╪═══════════╡
│ checkout 01          ┆ 2.346487 ┆ 2.31539   │
│ checkout 03          ┆ 1.192357 ┆ 1.16364   │
│ checkout 05          ┆ 0.260739 ┆ 0.259084  │
│ checkout 08          ┆ 0.244553 ┆ 0.245035  │
│ free shipping, run 3 ┆ 3.976966 ┆ 3.930189  │
└──────────────────────┴──────────┴───────────┘
```

## An unknown metric

A misspelled metric is refused:

```python
incr.program.record(store, table, "minute")
```

```text
InvalidArgument: metric='minute': a name is not one of the declared metrics
  allowed: 'revenue'
  try:     metric=<one of 'revenue'>
  code:    unknown_metric
```

## Which experiments count

Each experiment is included on a scale, or left out with a reason in the `reason` column of `to_frame()`. To see the ones left out:

```python
record.to_frame().filter(pl.col("reason").is_not_null()).select("experiment", "reason")
```

```text
shape: (1, 2)
┌─────────────┬────────┐
│ experiment  ┆ reason │
│ ---         ┆ ---    │
│ str         ┆ str    │
╞═════════════╪════════╡
│ checkout 10 ┆ no_run │
└─────────────┴────────┘
```

| Reason | What it means | What to do |
|---|---|---|
| `no_run` | The store holds no run of this name, or none before the day asked. | Save the result, or remove the row. |
| `not_randomized` | Units chose their arm, so the result is not of a randomized experiment. | Leave it out, or analyse it as a different question. |
| `allocation_mismatch` | The arms were not split as planned. | Find the cause before you use the result. |
| `trigger_mismatch` | The triggered units were not split as planned. The result's decision uses this word. | Find the cause before you use the result. |
| `no_row` | The result has several treatment arms and `arm=` is not given, or the metric's name is wrong. | Pass `arm=`, or check the name. |
| `other_definition` | The metric is measured another way: its kind, cap, floor, quantile, band or days differ from most others. For a metric read from a warehouse, also what each measure counts (a total, or a daily average) and over which days. | Measure it the same way, or leave it out. |
| `shared_index` | The experiments share the error of the index's weights, which an average does not shrink. | Leave it out of the record. |
| `no_plain_estimate` | The result keeps no arm averages, arm errors or counts, or an arm has under two units. | Analyse it again and save a new run, or leave it out. |
| `no_error_on_scale` | The result has no error on this scale, so no estimate is possible. | Analyse it again, or leave it out. |
| any other | The result gave no point on this scale, and its own reason is shown. | Read the result's own reason. |

A few notes do not remove an experiment. `small_arms` says one arm has fewer than 2,000 units. `ratio_unchecked` says the sample ratio was not checked, so the split is taken as planned. `read_plain` says the smaller arm holds under 45% of the units, so the plain averages are read.

## Experiments with looks

A look is a check of a result before its planned end. An experiment stopped at a look that happened to show a good result measures high, so the plain average of such experiments runs high too. An experiment with looks is read by its arms' plain averages and errors, which do not allow for stopping at a look. Its `monitored` column is true. Under ten included experiments on a scale, nothing corrects that: the experiment enters as measured, the note `monitored` says which, and `few_experiments` says the average is noisy. From ten on, it enters by the model's estimate, with the note `monitored_corrected`, and `measured` holds the plain mean beside it. In the simulation, programmes of five experiments, about 30% of them with looks, alike effects and even arms, had an average difference whose range held 93.5% of the time, against 95% stated.

### A result saved by an earlier release

An experiment with looks, or with a covariate and uneven arms, needs arm averages, arm errors and counts. Earlier releases did not save these, so the experiment is left out with `no_plain_estimate`. Analyse it again with this release and save the result under the same name. The record reads the latest run, so the experiment comes back. A record as of a day before that save still leaves it out, because it reads the older run.

## Lifts

A lift is the treatment's average relative to the control's.

Each lift first loses the small lean that a ratio of two noisy averages has, and the lean is larger when the arms are uneven. A lift is left out, and the experiment then counts on its difference alone, in two cases:

- its standard error on the log scale is 0.5 or more, or its arms' plain averages are too noisy for one. The note is `no_lift`, with the reason `unreliable_lift`.
- its own result gives a reason, such as `nonpositive_mean` (an arm's plain average at or below zero) or `zero_variance`. The note is `no_lift`, with that reason.

Two notes concern lifts. `skewed_lifts` says the lean may make a range of the average lift hold less often than stated. `lifts_uncorrected` says the result kept no arm errors, so its lift has no correction for the lean. When the lean is larger still, the average lift has no range, and the lift line gives the reason `lifts_too_skewed`.

## What the launched experiments added up to

`launched` says whether the change shipped, and `units` is how many units it reached in the period you report. A launched experiment with no units adds nothing to the total, and the note `launched_without_units` says so. One with units but no difference adds nothing either, and the note `launched_left_out` says so.

`record.shipped` gives the total and its fields. They are shown one by one here, in whole units, because the whole object prints long floats:

```python
f"{record.shipped.total:,.0f}", f"{record.shipped.lower:,.0f}", f"{record.shipped.upper:,.0f}"
f"{record.shipped.measured:,.0f}"
record.shipped.launched, record.shipped.counted
record.shipped.days, record.shipped.reason
```

```text
('203,555', '173,102', '234,161')
'206,304'
(5, 5)
(None, None)
```

- `total`: the model's sum of units times each experiment's effect, with `lower` and `upper` as its 95% range. The model weighs each experiment by its units. Here the total is below `measured`. Launches are usually picked for doing well, so their measured effects run high, and the model allows for that, which can put the total below the plain sum.
- `measured`: the plain sum of units times the measured difference. Use it to check `total` against your own count.
- `launched` and `counted`: how many changes shipped, and how many have units and a difference.
- `days`: the days of outcome each unit's effect covers, where the results say them. It is empty here, because the metric has no `days=`. Results that measured another window are left out as `other_definition`.
- `reason`: why there is no total. `measured` and the counts are still given when there is no total, for want of experiments or of the model; with `no_launches`, only `launched` is given.

Count units yourself: for 40,000 new users a week over 13 weeks, `units = 40_000 * 13`.

The total assumes that the launched changes add up, so their effects do not overlap, and that each unit is counted once, over the days the metric was read over.

The total is the figure in the shipped line. For a metric where lower is better, read the forecast and the total the other way: above zero, and a positive total, are losses.

If you kept a holdout, a group held back from every launch, analyse it as one experiment and scale it with `incr.sitewide.impact`; see [Sitewide](sitewide.md). A holdout measures what the launches added up to directly, so it is the stronger number. The record's total is for when there is no holdout.

## As of a day

`before=` takes a day. The record reads only the runs saved before the start of that day, in UTC, so a run saved on that day is not seen. The example asks for the record as of today, then as of tomorrow:

```python
from datetime import UTC, datetime, timedelta

today = datetime.now(UTC).date()
print(incr.program.record(store, table, "revenue", before=today).lines[0].included)
print(
    incr.program.record(store, table, "revenue", before=today + timedelta(days=1)).lines[0].included
)
```

```text
0
12
```

Today gives nothing, because the runs were saved today. Tomorrow gives the twelve saved experiments. The table is not cut to that day: its `launched` and `units` are used as they are, so set them as of that day yourself.

## One effect over runs of the same change

Filter `record.estimates()` to the runs, and pass them to `incr.heterogeneity.test`:

```python
free = record.estimates().filter(pl.col("experiment").str.starts_with("free shipping"))
incr.heterogeneity.test(free)
```

```text
all: no sign that the effect differs between experiments (p = 0.24 on lift and 0.26 on diff)

metric  arm   scale  segments  finding       p_value  spread  pooled  pooled_lower  pooled_upper
null    null  lift   3         inconclusive  0.24     0.0057  0.1885  0.1583        0.2195
null    null  diff   3         inconclusive  0.26     0.1105  3.7833  3.2418        4.3248

metric  arm   segment               scale  effect  effect_lower  effect_upper  confidence  shrunk  shrunk_lower  shrunk_upper
null    null  free shipping, run 1  lift   0.1898  null          null          null        0.1893  0.1718        0.2072
null    null  free shipping, run 2  lift   0.1758  null          null          null        0.1802  0.1612        0.1995
null    null  free shipping, run 3  lift   0.2004  null          null          null        0.1962  0.1769        0.2159
null    null  free shipping, run 1  diff   3.8281  null          null          null        3.8122  3.4882        4.1362
null    null  free shipping, run 2  diff   3.5484  null          null          null        3.6315  3.2782        3.9849
null    null  free shipping, run 3  diff   3.9770  null          null          null        3.9080  3.5622        4.2537
```

The first line says whether the runs share one effect. The first table gives the pooled effect with its range. `spread` is how much the runs vary. Each run's shrunk estimate is pulled toward the pooled effect, in proportion to how much that run knows.

Two runs give a pooled effect without a range, because a range needs three:

```python
incr.heterogeneity.test(free.head(2))
```

```text
all: no sign that the effect differs between experiments (p = 0.333 on lift and 0.292 on diff)

metric  arm   scale  segments  finding       p_value  spread  pooled  pooled_lower  pooled_upper  reason
null    null  lift   2         inconclusive  0.333    0.0000  0.1827  null          null          interval_needs_three_segments
null    null  diff   2         inconclusive  0.292    0.0623  3.6870  null          null          interval_needs_three_segments

metric  arm   segment               scale  effect  effect_lower  effect_upper  confidence  shrunk  shrunk_lower  shrunk_upper
null    null  free shipping, run 1  lift   0.1898  null          null          null        0.1884  0.1691        0.2081
null    null  free shipping, run 2  lift   0.1758  null          null          null        0.1771  0.1581        0.1965
null    null  free shipping, run 1  diff   3.8281  null          null          null        3.8018  3.4413        4.1624
null    null  free shipping, run 2  diff   3.5484  null          null          null        3.5741  3.2169        3.9313
```

The pooled effect differs from the record's average in its centre as well as its range. The record counts each experiment once. The pooled effect weighs each run by how much it knows. The record's average covers all twelve experiments, and the pooled effect covers only the three runs.

## How often the ranges hold

We simulated 19 settings, with 200 programmes at each. The metric was a heavily skewed mean. In most settings the true effects were alike. In the "a few very large" settings, 5% of experiments had effects drawn from a much wider spread. The settings varied the number of experiments, the arms, the sizes, looks and a covariate. The [method note](https://github.com/kylejcaron/increment/blob/main/docs/development/methods/program.md#11-what-was-measured) gives them all.

Not simulated: other metrics (conversions, ratios, percentiles, retention, means that are not skewed), clustered users, and several treatment arms. The rule that leaves out a lift too noisy to report left out 7 of the 134,000 simulated experiments, too few to measure it; it rests on a probe that draws averages directly (method note, section 2).

A range held when it contained the truth. Where effects were alike, the average's range held 91.5% to 97.5% of the time, the forecast's 90.5% to 100%, and the total's 94.3% to 99.2%, against 95% stated. With a few very large effects, the total's range held 85.3% to 97.5%, and below 90% in four settings.

The lowest range for a next difference was in one setting: 100 experiments, arms of 9,000 and 1,000, with effects alike. It held 90.5%, and the range for the next lift held 96.5% in that setting.

At uneven arms with a few very large effects, the truth lay above the total's range in 46 of 47 misses. With even arms the misses fell on both sides.

## What the record cannot do

The forecast and the total come from a model fitted to the experiments, so read them with care when there are few. Its other limits are these:

- launched changes are assumed to add up without overlap, as [the total](#what-the-launched-experiments-added-up-to) assumes;
- with few experiments the forecast and the total lean on the model;
- a run saved on or after the day in `before=` is not seen;
- a lift that is too noisy to report is dropped, as [Lifts](#lifts) says;
- long-term metrics, encouragement designs, and results that are not of a randomized experiment, are not read.

When the experiments' errors differ too much for the model to be fitted to the precision it needs, the forecast and the total are missing, with the reason `model_not_integrated`, and the averages and the plain sum stay. A forecast that cannot be integrated on its own is missing alone, and the total stays. The limits of the record are in [the limitations](../limitations.md#track-record).
