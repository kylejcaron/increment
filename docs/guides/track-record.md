# Track record

A track record answers three questions about a programme's past experiments: what they moved the metric on average, what the next one is likely to do, and what the launched changes added up to. `incr.program.record` answers them from results saved with `incr.Store`.

## What you need

- **A store.** The folder your results were saved to with `store.save(result, name)`, opened as `incr.Store("results/")`. Each name is one experiment.
- **A table with one row per experiment.** It needs an `experiment` column, with the names given to `store.save`. Optional: `launched`, true for a launched experiment, and `units`, how many units the launch reached in the period you report. Without `launched`, an experiment counts as launched when `units` is above zero.
- **The metric's name**, the same in every result. A name no result has is refused, and the message lists the names there are.
- **`arm=`**, when results have several treatment arms. Without it, such a result has no single row and is left out.
- **One run per name.** The record reads each name's latest run only. Save a second run of a change under its own name, such as `free shipping, run 2`, and it counts as an experiment of its own.
- **`before=`**, to see the record as of a day. See [As of a day](#as-of-a-day).

## A complete example

The example simulates twelve experiments and saves each one; three are runs of one change. Your results replace the simulation.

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

The next block takes each experiment once, with its latest run, and sets `launched` from the decision: here a decision that begins with `shipped` is a launch. Your team's rule goes there, because `decided` is free text. It also adds `units` and a row for `checkout 10`, an experiment with no saved run.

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
lift: the next experiment's true effect is above zero with a chance of 66%, and lies between -11.0% and +17.2% with a chance of 95%
diff: the next experiment's true effect is above zero with a chance of 66%, and lies between -2.44 and +3.31 with a chance of 95%
shipped: units times each launched experiment's modelled difference add up to +204,000 in all, with a 95% range between +173,000 and +234,000; units times measured difference add up to +206,000; 5 of 5 launched experiments are counted
left out: the store holds no run of this experiment, or none before the day asked: 'checkout 10'
```

Each line is explained in [What each line says](#what-each-line-says).

## What each line says

**The first line** gives how many experiments are included on each scale, of how many. Here 12 of 13.

**The table** has one row per scale. A lift is a fraction: `0.0426` is 4.3%. `diff` is in the metric's unit, here revenue per user, so `0.9465` is 95 cents. Each average has a 95% range. It is the mean effect of these experiments, not a forecast; for a lift it is their compound average, so it is not the mean of the `lift` column. `wins` and `losses` count `better` and `worse` findings, and `judged` counts experiments with any of the four findings. All three count only where the metric has a `better=`; otherwise they are 0. An experiment that measured below zero without a `worse` finding is not a loss.

**The forecast** gives the chance that the next experiment's true effect is above zero, with a range that holds it with a chance of 95%. It forecasts the change's real effect, not the next measured result. With few experiments it is a rough guide.

**The shipped line** adds up the launched experiments: units times each one's modelled difference. The total assumes the launched effects add up without overlap, and each unit is counted once over the days the metric was read. Launches are often picked for doing well, so the model pulls each effect towards the others, which can put the total below `measured`. For a metric where lower is better, read the forecast and the total the other way.

```python
f"{record.shipped.total:,.0f}", f"{record.shipped.lower:,.0f}", f"{record.shipped.upper:,.0f}"
f"{record.shipped.measured:,.0f}"
record.shipped.launched, record.shipped.counted
```

```text
('203,538', '173,081', '234,118')
'206,304'
(5, 5)
```

- `total`, with `lower` and `upper`: the total and its 95% range.
- `measured`: the sum of units times each launch's measured difference, to check against your own count.
- `launched` and `counted`: how many changes shipped, and how many are counted.

If you kept a holdout, a group held back from every launch, analyse it as one experiment and scale it with `incr.sitewide.impact` ([Sitewide](sitewide.md)). It measures what the launches added up to directly, so it is the stronger number.

**The `left out` line** prints one reason per kind of exclusion, naming up to five experiments. [Which experiments count](#which-experiments-count) lists the reasons.

**The notes** come last. This smaller record prints one:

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
lift: the next experiment's true effect is above zero with a chance of 62%, and lies between -8.7% and +11.6% with a chance of 95%
diff: the next experiment's true effect is above zero with a chance of 63%, and lies between -1.84 and +2.24 with a chance of 95%
shipped: units times each launched experiment's modelled difference add up to +135,000 in all, with a 95% range between +107,000 and +162,000; units times measured difference add up to +139,000; 3 of 3 launched experiments are counted
note: there are fewer than ten experiments, so the average is noisy: 'checkout 01', 'checkout 02', 'checkout 03', 'checkout 04', 'checkout 05' and 1 more
```

`few_experiments` means fewer than ten experiments on a scale. Each note has a `code`, and `details["experiments"]` names the experiments it covers:

```python
[(note.code, note.details["experiments"]) for note in small.notes]
```

```text
[('few_experiments', ['checkout 01', 'checkout 02', 'checkout 03', 'checkout 04', 'checkout 05', 'checkout 06'])]
```

**As data.** `record.lines` gives each scale's figures. `record.to_frame()` gives one row per experiment, with these columns: `experiment`, `diff`, `diff_se`, `lift`, `log_lift_se`, `finding`, `monitored`, `plain`, `launched`, `units`, `corrected` and `reason`. `corrected` is a counted launch's model effect, the figure the total adds up.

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
│ checkout 01          ┆ 2.346487 ┆ 2.314352  │
│ checkout 03          ┆ 1.192357 ┆ 1.164729  │
│ checkout 05          ┆ 0.260739 ┆ 0.259553  │
│ checkout 08          ┆ 0.244553 ┆ 0.245489  │
│ free shipping, run 3 ┆ 3.976966 ┆ 3.927215  │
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
| `no_run` | No run of this name, or none before the day asked. | Save the result, or remove the row. |
| `not_randomized` | Units chose their arm. | Leave it out, or analyse it as a different question. |
| `allocation_mismatch` | The arms were not split as planned. | Find the cause first. |
| `trigger_mismatch` | Triggered units were not split as planned. | Find the cause first. |
| `no_row` | No row for the metric and arm: several treatment arms and no `arm=`, a wrong metric name, or a result by segment. | Pass `arm=`, check the name, or analyze without `by=`. |
| `other_design` | An encouragement or an interleaved design, which measures another effect than giving the change to everyone. | Leave it out of the record. |
| `shared_index` | A long-term metric. Its error shares the index's weights, which an average does not shrink. | Leave it out of the record. |
| `no_plain_estimate` | No arm averages, errors or counts, or an arm has under two units. | Analyse again with this release, or leave it out. |
| `no_error_on_scale` | No error on this scale. | Analyse again, or leave it out. |
| any other | The result's own reason is shown. | Read it there. |

Each note says how an experiment is read, or what it adds to the total:

- `monitored`: it had looks, so its arms' plain averages are read, with no allowance for stopping at a look. Averages that include it run high when it was stopped at a good look.
- `read_plain`: with a covariate, the smaller arm holds under 45% of the units, so the plain averages and errors are read.
- `ratio_unchecked`: the sample ratio was not checked, so the split is taken as planned.
- `small_arms`: one arm has fewer than 2,000 units, so its estimate is noisy.
- `no_lift`: there is no lift, so the experiment counts on its difference alone.
- `launched_without_units`: a launch with no units adds nothing to the total.
- `launched_left_out`: a launch with units but no difference adds nothing to the total.

## As of a day

`before=` takes a day, in UTC. The record reads runs saved before that day starts, so a run saved that day is not seen. The example asks for the record as of today, then as of tomorrow:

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

Today gives nothing, and tomorrow gives the twelve saved experiments. The table is not cut to that day, so set its `launched` and `units` as of that day yourself.

## One effect over runs of the same change

`record.estimates()` leaves out experiments with looks, which a pooled effect cannot correct. Filter it to the runs, and pass them to `incr.heterogeneity.test`:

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

The first line says whether the runs share one effect. The table gives the pooled effect with its range, and each run's shrunk estimate is pulled toward it. The pooled effect covers only these runs, not the record's average. Two runs give no range, because a range needs three.

## What the record cannot do

Long-term metrics, encouragement designs, and results that are not of a randomized experiment are not read. Where the model cannot be fitted, the forecast and the total are missing, with the reason `model_not_integrated`.

The simulated shares, in the [method note](https://github.com/kylejcaron/increment/blob/main/docs/development/methods/program.md#10-what-was-measured), are approximate. A few very large effects can leave the total's range well below 95%, and uneven arms (9,000 to 1,000) can leave the next difference's range low. [The limitations](../limitations.md#track-record) list the record's own limits, among them that results of one name are not checked to measure the same thing.
