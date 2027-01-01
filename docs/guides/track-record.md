# Track record

A track record answers three questions about a programme's past experiments: what they moved the metric on average, what the next one is likely to do, and what the launched changes added up to. `incr.program.record` answers them from results saved with `incr.Store`.

## What you need

- **A store.** The folder your results were saved to with `store.save(result, name)`, opened as `incr.Store("results/")`.
- **A table with one row per experiment.** It needs an `experiment` column, with the names given to `store.save`. Only listed names are read. `units` is optional: how many units the launch reached in the period you report, a number of 0 or more, or missing. Without a `launched` column, units above zero count as launched. With one, it decides every row, and a blank counts as not launched, so fill it for every row, for example `launched = units > 0`, and set a change whose units are pending to true. A switchback's units are its windows.
- **The metric's name**, the same in every result. A name no result has is refused, and the message lists the names there are.
- **`arm=`**, when results have several treatment arms; without it, such results are left out.
- **One row per experiment.** Each name in the table counts once, from its latest run. Two runs of one change saved under two names count twice in the average, the forecast and the counts, and in the total if both have `units`. To count the change once, list one of its runs. To combine several runs, see [One effect over runs](#one-effect-over-runs-of-the-same-change).
- **`before=`**, to see the record as of a day. See [As of a day](#as-of-a-day).

## A complete example

The example simulates twelve experiments and saves each one; your results replace it. Three are runs of one change, so they count three times in its average and forecast. Only run 3 has `units`, so the total counts it once. `incr.Randomized(allocation=...)` is the split you planned, not the one you got: with uneven arms, pass the planned split, such as `{"control": 0.9, "treatment": 0.1}`.

```python
import numpy as np
import polars as pl
import increment as incr

rng = np.random.default_rng(3)
store = incr.Store("results/")
effects = {f"checkout {number:02d}": rng.normal(0.5, 1.0) for number in range(1, 10)}
shipping = rng.normal(0.5, 1.0)  # one change, saved three times
effects |= {f"free shipping, run {number}": shipping for number in range(1, 4)}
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
    run = store.save(result, name)
```

The next block takes each experiment once, with its latest run, and adds its `units`. It also adds a row for `checkout 10`, an experiment with no saved run. A result by segment saved under its own name, as the [store](store.md) guide advises, is a row of `store.runs()` too: list the experiments' names yourself, or filter those out. The table says which launches reached units.

```python
table = store.runs().unique("experiment", keep="last", maintain_order=True).select("experiment")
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
shape: (2, 2)
┌──────────────────────┬─────────┐
│ experiment           ┆ units   │
│ ---                  ┆ ---     │
│ str                  ┆ f64     │
╞══════════════════════╪═════════╡
│ free shipping, run 3 ┆ 15000.0 │
│ checkout 10          ┆ null    │
└──────────────────────┴─────────┘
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
lift: the next experiment's true effect is above zero with a chance of 64%, and lies between -20.4% and +35.9% with a chance of 95%
diff: the next experiment's true effect is above zero with a chance of 65%, and lies between -4.77 and +6.53 with a chance of 95%
shipped: units times each launched experiment's modelled difference add up to +206,000 in all, with a 95% range between +175,000 and +237,000; units times measured difference add up to +206,000; 5 of 5 launched experiments are counted
left out: the store holds no run of this experiment, or none before the day asked: 'checkout 10'
```

## What each line says

**The first line** counts the experiments included on each scale. Here 12 of 13.

**The table** has one row per scale. A lift is a fraction: `0.0426` is 4.3%. `diff` is in the metric's unit, here revenue per user, so `0.9465` is 95 cents. Each average has a 95% range, and is the mean effect of these experiments, not a forecast. A lift's average is compound: it averages the logs of one plus each lift and converts back, so it is not the mean of the `lift` column, which is 0.0471 here. `wins` and `losses` count `better` and `worse` findings; `judged` counts experiments with a finding: `better`, `worse`, `no_worse` or `inconclusive`. Without `better=` a metric has no findings, so all three print 0.

**The forecast** gives the chance that the next experiment's true effect is above zero, with a range that holds it with a chance of 95%. Above zero means the change raised the metric, whatever `better=` says. Where `better="lower"`, that is a loss, so the chance above zero is the chance of a loss.

**The shipped line** adds up units times each launch's modelled difference, in the metric's unit; the difference is measured over the days the metric was read. The model shrinks each measured difference towards the average of the programme's experiments, so the total differs from `measured`, which adds up the measured differences. The total assumes the launched changes add up without overlap, each unit counted once over the metric's window. Where `better="lower"`, a positive total is a rise, which is worse. If no launch has both units and a difference, the line says there is no total, and `record.shipped.reason` is `none_counted`.

```python
f"{record.shipped.total:,.0f}", f"{record.shipped.lower:,.0f}", f"{record.shipped.upper:,.0f}"
f"{record.shipped.measured:,.0f}"
record.shipped.launched, record.shipped.counted
```

```text
('205,830', '174,846', '236,830')
'206,304'
(5, 5)
```

- `total`, with `lower` and `upper`: the total and its 95% range.
- `measured`: the sum of units times each launch's measured difference, to check against your own count.
- `launched` and `counted`: how many changes shipped, and how many are counted.

If you kept a holdout, a group held back from every launch, analyse it as one experiment and scale it with `incr.sitewide.impact` ([Sitewide](sitewide.md)). It measures what the launches added up to directly, so it is the stronger number.

**The `left out` line** names the excluded experiments. [Which experiments count](#which-experiments-count) gives the reasons.

This smaller record prints a note:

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
lift: the next experiment's true effect is above zero with a chance of 58%, and lies between -21.3% and +30.7% with a chance of 95%
diff: the next experiment's true effect is above zero with a chance of 58%, and lies between -4.81 and +5.44 with a chance of 95%
shipped: units times each launched experiment's modelled difference add up to +138,000 in all, with a 95% range between +109,000 and +166,000; units times measured difference add up to +139,000; 3 of 3 launched experiments are counted
note: there are fewer than ten experiments, so the average is noisy: 'checkout 01', 'checkout 02', 'checkout 03', 'checkout 04', 'checkout 05' and 1 more
```

Each note has a `code`, and `details["experiments"]` names the experiments it covers:

```python
[(note.code, note.details["experiments"]) for note in small.notes]
```

```text
[('few_experiments', ['checkout 01', 'checkout 02', 'checkout 03', 'checkout 04', 'checkout 05', 'checkout 06'])]
```

**As data.** `record.lines` gives each scale's figures: `scale`, `experiments` (in the table), `included`, `average`, `average_lower`, `average_upper`, `chance_above_zero`, `next_lower`, `next_upper`, `wins`, `losses`, `judged` and `reason`. `record.to_frame()` gives one row per experiment, with these columns: `experiment`, `diff`, `diff_se`, `lift`, `log_lift_se`, `finding`, `monitored`, `plain`, `launched`, `units`, `corrected` and `reason`. `corrected` is a counted launch's model effect, the figure the total adds up.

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
│ checkout 01          ┆ 2.346487 ┆ 2.333964  │
│ checkout 03          ┆ 1.192357 ┆ 1.188713  │
│ checkout 05          ┆ 0.260739 ┆ 0.265779  │
│ checkout 08          ┆ 0.244553 ┆ 0.249742  │
│ free shipping, run 3 ┆ 3.976966 ┆ 3.954334  │
└──────────────────────┴──────────┴───────────┘
```

## Which experiments count

Each experiment is included on a scale, or left out with a `reason`. To see the ones left out:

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
| `no_run` | The store holds no run of this experiment, or none before the day asked. | Save the result, or remove the row. |
| `not_randomized` | Units chose their arm. | Leave it out, or analyse it as a different question. |
| `allocation_mismatch` | The arm sizes do not fit the planned shares. | Find out why before you read a result: assignment, logging or the plan is wrong. |
| `trigger_mismatch` | All users fit the planned shares, and those the trigger picked do not. | Compare all users, or take as trigger what happens before the arms can differ. |
| `no_row` | No row for this metric and arm: `arm=` is missing, the name is wrong, or the result is by segment. | Pass `arm=`, check the name, or analyze the whole experiment without `by=` and save that. |
| `other_design` | The design measures another effect than giving the change to everyone, such as an interleaved or an encouragement design, so it is not averaged with ordinary experiments. | Leave it out of the record. |
| `shared_index` | The experiments are scored by one long-term index and share its error, which an average does not shrink. | Leave it out of the record. |
| `no_plain_estimate` | The result keeps no arm averages, arm errors or counts, or an arm has under two units. | Analyse again with this release, or leave it out. |
| `no_error_on_scale` | The result has no error on this scale, so there is no estimate here. | Nothing to fix if the other scale has one, which it then counts on; otherwise leave it out. |
| any other | The result's own reason is shown. | Read it there. |

A clustered experiment shows a lift, but with no error on the log scale the record cannot average it; a switchback has no lift it can average. Each counts on its difference alone. A percentile has a lift and no difference, so it counts on lifts alone and never in the total.

A line or the total can have one of three reasons of its own. They are in `record.lines` and `record.shipped`, not in `to_frame()`:

| Reason | What it means | What to do |
|---|---|---|
| `too_few_experiments` | Fewer than two experiments have an estimate on this scale, so the line has no average, forecast or total. | Save more experiments, or read the other scale. |
| `none_counted` | No launched experiment has units and a difference, so the total is left out. | Give the units, or find each launch's reason in the notes below. |
| `model_not_integrated` | The model of the effects could not be integrated to the precision it needs, so this scale's forecast and total are left out. The plain average and its range stay. | Read the average. The forecast and the total are not given for this scale. |

Most notes need nothing from you:

| Note | What it means | What to do |
|---|---|---|
| `few_experiments` | There are fewer than ten experiments, so the average is noisy. | Read the average as rough. |
| `monitored` | The experiment had looks, so its plain averages are read, with no allowance for stopping at a look. It is left out of `estimates()`. | Nothing to fix. Averages that include it can look better than the truth. |
| `read_plain` | An experiment with a covariate has a smaller arm under 45% of the units, so the plain averages and errors are read. | Nothing to do. |
| `ratio_unchecked` | The sample ratio was not checked, so the split is taken as planned. | Check the split yourself. |
| `small_arms` | One arm has fewer than 2,000 units, so its estimate is noisy. | Nothing to do. |
| `no_lift` | There is no lift, so the experiment counts on differences alone. The note gives each experiment's reason: `unreliable_lift`, an arm's value is too close to zero for its noise; `nonpositive_mean`, an arm's average is zero or below; `no_error_on_scale`, the result has no error on the lift; or the result's own reason. | Nothing to do. |
| `launched_without_units` | The experiment launched but has no units, so it adds nothing to the total. | Give its units, to count it in the total. |
| `launched_left_out` | The experiment launched with units but has no difference, so it adds nothing to the total. | Find its reason in the experiment reasons table above. A percentile has none, since its lift is counted and the total needs a difference: count its launch yourself, if you need it. |

## As of a day

`before=` takes a day, in UTC. The record reads each experiment's last run saved before that day starts, so a run saved that day is not seen. A backlog loaded today has no history before today: as of an earlier day, it reads as nothing. The first run's day, then the day after the last:

```python
from datetime import timedelta

runs = store.runs()
first = runs["saved"].min().date()
last = runs["saved"].max().date()
print(incr.program.record(store, table, "revenue", before=first).lines[0].included)
print(
    incr.program.record(store, table, "revenue", before=last + timedelta(days=1)).lines[0].included
)
```

```text
0
12
```

The table is not cut to that day, so set `units` (and `launched`, if you use it) as of that day yourself.

## One effect over runs of the same change

`record.estimates()` leaves out experiments with looks, which a pooled effect cannot correct. An experiment without arm counts, such as a switchback, makes the pooled difference weight every row by its error; it has no lift, so the pooled lift is as before. Leave it out where you read the difference and other experiments have one arm much smaller. Filter the table to the runs, and pass them to `incr.heterogeneity.test`:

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

The first table gives the pooled effect with its range; the second, each run's own effect and shrunk estimate. The pooled figures are data too:

```python
pooled = incr.heterogeneity.test(free).to_frame()
pooled.select("scale", "pooled", "pooled_lower", "pooled_upper")
```

```text
shape: (2, 4)
┌───────┬──────────┬──────────────┬──────────────┐
│ scale ┆ pooled   ┆ pooled_lower ┆ pooled_upper │
│ ---   ┆ ---      ┆ ---          ┆ ---          │
│ str   ┆ f64      ┆ f64          ┆ f64          │
╞═══════╪══════════╪══════════════╪══════════════╡
│ lift  ┆ 0.188489 ┆ 0.158307     ┆ 0.219458     │
│ diff  ┆ 3.783276 ┆ 3.241759     ┆ 4.324793     │
└───────┴──────────┴──────────────┴──────────────┘
```

With two runs the test gives a pooled point and no range, since a range needs three: report the point as from two runs, with each run's `diff` and `diff_se` from `record.estimates()`.

## What the record cannot do

Long-term metrics, interleaved and encouragement designs, and results that are not of a randomized experiment are not read. Where the model of the effects cannot be integrated to the precision it needs, the scale has no forecast, and its reason is `model_not_integrated`.

Simulated over 200 programmes for each setting (a total counts only the programmes in which something launched), how often each range held its true value:

- Ordinary experiments (10 of them, even arms of 5,000 each): the average difference's range held 95.0% of the time, the next difference's 99.5% and the total's 98.4%.
- Precise experiments (control's spread a tenth as large): the next difference's range held 99.5% and the total's 96.0%.
- A few very large effects (100 experiments, arms of 9,000 to 1,000): the total's range held 86.5%, short of 95%; the truth was above the range in 13.5% of programmes and below it in 0%.
- Uneven arms (100 alike experiments, arms of 9,000 to 1,000): the next difference's range held 94.5% and the average lift's 93.0%.
- Experiments with looks (30 of them, 30% looked at up to five times, even arms): the average difference's range held 95.0%.

The [method note](https://github.com/kylejcaron/increment/blob/main/docs/development/methods/program.md#10-what-was-measured) says what was measured. [The limitations](../limitations.md#track-record) list the record's other limits. Measure again with `uv run python -m validation track_record`.
