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
        metrics=[incr.mean("revenue", better="higher")],
    )
    _ = store.save(result, name)
```

Next is a table of the experiments. `launched` says whether the change shipped, and `units` says how many units it reached. `checkout 13` is in the table, but it has no saved run.

```python
table = pl.DataFrame(
    {
        "experiment": names + ["checkout 13"],
        "launched": [
            True,
            False,
            True,
            False,
            True,
            False,
            False,
            True,
            False,
            False,
            True,
            False,
            False,
        ],
        "units": [40_000, 0, 25_000, 0, 60_000, 0, 0, 30_000, 0, 0, 15_000, 0, 0],
    }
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
shipped: the launched experiments added +1.84e+05 in all, between +1.53e+05 and +2.15e+05; the plain sum is +1.89e+05, with 5 of 5 launched experiments counted
note: the sample ratio was not checked, so the split is taken as planned: 'checkout 01', 'checkout 02', 'checkout 03', 'checkout 04', 'checkout 05', 'checkout 06', 'checkout 07', 'checkout 08', 'checkout 09', 'checkout 10', 'checkout 11', 'checkout 12'
```

## What each line says

The record has one line per scale. `lift` is the relative change: `0.0277` is about 2.8% more revenue per user. `diff` is the change in the metric's own units, here dollars per user.

`average` is the mean effect of the experiments that were read, with equal weight for each. Losses are included. `average_lower` and `average_upper` give the range the mean is expected to fall in. This is the mean effect of these experiments. It is not a forecast of the next one.

`wins` counts the experiments with the finding `better`, and `losses` those with `worse`. `judged` counts experiments with any of the four findings. A metric with no `better=` has no finding, so nothing is judged. Here six experiments won, one lost, and twelve were judged. The other five were `no_worse` or `inconclusive`.

The forecast reads: the next experiment's effect is above zero with a chance of 68%, and is expected between -7.2% and +12.2%. The chance comes from the model fitted to these experiments. The range is where the next effect should fall. Twelve experiments is a small base for a forecast, so read it as a rough guide.

Each line is a `RecordLine`. Its fields are `scale`, `experiments`, `included`, `average`, `average_lower`, `average_upper`, `measured`, `chance_above_zero`, `next_lower`, `next_upper`, `wins`, `losses`, `judged` and `reason`. `measured` is the plain mean, and it is set only when some experiments with looks were corrected. `reason` says why a number is missing, such as `too_few_experiments`.

## Which experiments count

`record.to_frame()` has one line per experiment in the table, with the reason it counts or does not. An experiment is left out of the averages when its result cannot give a plain estimate.

| What happened | Does it count? | The reason or note you will see |
|---|---|---|
| No saved run, or none before `before=` | No | `no_run` |
| The arms were not split as planned | No | `sample_ratio_mismatch` |
| The result shares the error of an index, as a long-term metric does | No | `shared_index` |
| No single row for this metric and arm, as with an encouragement design | No | `no_row` |
| The metric was measured another way: kind, cap, floor, q, band or days differ | No | `other_definition` |
| The result keeps no arm averages, arm errors or counts, or an arm has under two units | No | `no_plain_estimate` |
| The result has no error on this scale | No | `no_error_on_scale` |
| The sample ratio was not checked | Yes, taken as planned | note `ratio_unchecked` |
| The experiment had looks | Yes | note `monitored` or `monitored_corrected` |
| One arm has under 2,000 units | Yes | note `small_arms` |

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
│ checkout 12 ┆ 0.903272 ┆ 0.188743 ┆ 0.045509 ┆ … ┆ false    ┆ 0.0   ┆ null      ┆ null   │
│ checkout 13 ┆ null     ┆ null     ┆ null     ┆ … ┆ false    ┆ 0.0   ┆ null      ┆ no_run │
└─────────────┴──────────┴──────────┴──────────┴───┴──────────┴───────┴───────────┴────────┘
```

## Experiments with looks

A look is a check of the results before the experiment ends. With fewer than ten experiments on a scale, an experiment with looks enters as measured: `average` is then the plain mean, and `measured` is empty. The note `monitored` says so, and the note `few_experiments` says the average is noisy. From ten experiments on, it enters by the model's estimate of its effect instead, and the note `monitored_corrected` says so. `average` is then the corrected estimate, and `measured` holds the plain mean beside it.

## Lifts

A lift is left out when its error is too large to report. The experiment then counts on its difference alone. The note `no_lift` names those experiments, and their reason is `unreliable_lift`. Three more notes concern lifts. `skewed_lifts` says a range of the average lift may hold less often than stated. `lifts_uncorrected` says the result kept no arm errors, so its lift is averaged without a correction for skew. On the lift line, the reason `lifts_too_skewed` means no range is given for the average lift.

## What the launched experiments added up to

`launched` says whether the change shipped. `units` is how many units it reached in the period you report, and it is `0` where nothing shipped. A launched experiment with no units adds nothing to the total, and the note `launched_without_units` says so. A launched experiment with units but no difference adds nothing either, and the note `launched_left_out` says so.

```python
record.shipped
```

```text
Shipped(total=183862.8165557371, lower=153144.93006935733, upper=214604.11005111257, measured=188685.18117422407, launched=5, counted=5, days=None, reason=None)
```

`record.shipped` has these fields:

- `total`: the model's sum of units times each experiment's effect, with `lower` and `upper` as its range.
- `measured`: the plain sum of units times the measured difference. Use it to check `total` against your own count.
- `launched` and `counted`: how many changes shipped, and how many of them have units and a difference.
- `days`: the window of the metric in days, when every experiment on the difference shares one. It is empty here, because the metric has no `days=`, and it is also empty when the experiments disagree.
- `reason`: why there is no total, such as `no_launches`.

The total assumes that the launched changes add up, so their effects do not overlap. It also assumes that each unit is counted once, over the window of the metric and nothing after it.

How many units a change reached is yours to say. Count the users who got it in the period you report. For example, a change that reached 40,000 new users a week, reported for 13 weeks, with the metric counted over each user's first 7 days: `units = 40_000 * 13`. Each week brings new users, and each is counted once.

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

`record.estimates()` gives one row for each experiment that has an estimate. Its columns are `experiment`, `diff`, `diff_se`, `lift`, `log_lift_se`, `n_control`, `n_treatment` and `control`. It leaves out monitored experiments and those with no estimate, so `checkout 13` is not in it. Pass the table to `incr.heterogeneity.test` to ask whether the experiments share one effect:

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

Here the effects differ, because the simulation gave each experiment its own effect. The test weighs each experiment by how much it knows, and it asks whether they share one effect. The record counts each experiment once and assumes nothing about how effects vary. Here the averages agree, but the test's range is wider, because it allows for how much the effects vary. With unequal errors the averages can differ too, since the test weighs each experiment by how much it knows.

## What the record cannot do

The record assumes that launched changes add up without overlap. The forecast and the total come from a model fitted to the experiments, so they are rough when there are few experiments. It cannot use a run saved after the day in `before=`. It withholds a lift whose arm average is too close to zero for its noise. When the experiments' errors differ too much for the model to be fitted, the record gives no forecast and no total, and both carry the reason `model_not_integrated`. Long-term metrics and encouragement designs are not read. The full list is on [the limitations page](../limitations.md).
