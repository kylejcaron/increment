# Keep and share results

One result is a file: `result.save(path)`, `incr.load(path)`. To keep every run of an experiment with what was decided, use a store: a folder, or a schema of your warehouse with `incr.Store(con, schema="experiments")`.

```python
half = incr.Randomized(allocation={"control": 0.5, "treatment": 0.5})
spec = incr.Spec(
    arm="variant",
    control="control",
    design=half,
    metrics=[incr.mean("revenue", role="primary", better="higher")],
)
store = incr.Store("results/")
_ = store.save(incr.analyze(df.head(2_000), spec), "checkout", run="week 1")
_ = store.save(
    incr.analyze(df, spec),
    "checkout",
    run="final",
    decided="shipped to everyone",
    decided_by="kyle",
)
store.runs("checkout").drop("experiment", "saved")
store.history("checkout", metric="revenue").select(
    "run", "effect", "effect_lower", "effect_upper", "finding"
)
```
```text
shape: (2, 5)
┌────────┬─────────┬──────────────────────┬─────────────────────┬────────────┐
│ run    ┆ verdict ┆ reasons              ┆ decided             ┆ decided_by │
│ ---    ┆ ---     ┆ ---                  ┆ ---                 ┆ ---        │
│ str    ┆ str     ┆ str                  ┆ str                 ┆ str        │
╞════════╪═════════╪══════════════════════╪═════════════════════╪════════════╡
│ week 1 ┆ block   ┆ primary_inconclusive ┆ null                ┆ null       │
│ final  ┆ pass    ┆ null                 ┆ shipped to everyone ┆ kyle       │
└────────┴─────────┴──────────────────────┴─────────────────────┴────────────┘
shape: (2, 5)
┌────────┬──────────┬──────────────┬──────────────┬──────────────┐
│ run    ┆ effect   ┆ effect_lower ┆ effect_upper ┆ finding      │
│ ---    ┆ ---      ┆ ---          ┆ ---          ┆ ---          │
│ str    ┆ f64      ┆ f64          ┆ f64          ┆ str          │
╞════════╪══════════╪══════════════╪══════════════╪══════════════╡
│ week 1 ┆ 0.030503 ┆ -0.056583    ┆ 0.125628     ┆ inconclusive │
│ final  ┆ 0.056085 ┆ 0.026849     ┆ 0.086152     ┆ better       │
└────────┴──────────┴──────────────┴──────────────┴──────────────┘
```

`store.load("checkout")` gives the last run, `run="week 1"` a named one, `before="2025-03-01"` the last one before a day. A name is never overwritten; left out, it is the time. `verdict` is what the result concluded, `decided` what you did about it. Give the results by segment a name of their own, such as `"checkout by country"`, so that the last run stays the one that decides.

## It changed since yesterday

Two things move a result: new users come in, or old rows are corrected. Run yesterday's table cut to yesterday's days beside today's, and read the counts and the means side by side. `store.history` shows the effects run by run; this shows why they moved.

```python
then = incr.analyze(df.filter(pl.col("enrolled_on") <= pl.date(2025, 3, 19)), spec)
now = incr.analyze(df, spec)
then.to_frame(detail="full").join(
    now.to_frame(detail="full"), on=["metric", "arm"], suffix="_now"
).select(
    "metric",
    "arm",
    "n_control",
    "n_control_now",
    "treatment",
    "treatment_now",
)
```
```text
shape: (1, 6)
┌─────────┬───────────┬───────────┬───────────────┬───────────┬───────────────┐
│ metric  ┆ arm       ┆ n_control ┆ n_control_now ┆ treatment ┆ treatment_now │
│ ---     ┆ ---       ┆ ---       ┆ ---           ┆ ---       ┆ ---           │
│ str     ┆ str       ┆ i64       ┆ i64           ┆ f64       ┆ f64           │
╞═════════╪═══════════╪═══════════╪═══════════════╪═══════════╪═══════════════╡
│ revenue ┆ treatment ┆ 9576      ┆ 10084         ┆ 17.177084 ┆ 17.151356     │
└─────────┴───────────┴───────────┴───────────────┴───────────┴───────────────┘
```

The control count grew from 9,576 to 10,084: new users came in, and the means moved with them. A corrected row shows the other way round: the counts stay, and a mean moves. Then the earlier numbers are not comparable any more.

## One page to send around

Readers see a metric's `name=`, so give it one they would use; `symbols=` goes by the same name.

```python
board = spec.replace(
    metrics=[incr.mean("revenue", name="Revenue per visitor", role="primary", better="higher")]
)
incr.dashboard.html(
    df,
    board,
    path="checkout.html",
    by=["country"],
    title="New checkout",
    parts=["readout", "explore", "report"],
    symbols={"Revenue per visitor": "$"},
)
```

The file opens anywhere and loads nothing from the network. It has four tabs, in this order, and `parts=` keeps the ones you name:

- **Readout**: the primary effect, whether the plan passes, and the table of effects. Click a metric to open its evidence. *About this experiment* under the table holds the plan, how to read the intervals, and what the page does not show. `about={"Owner": "kyle"}` adds your own lines to the plan.
- **Explore**: effects by segment (`by=`), over time (`trend=`) and interactions (`interactions=incr.overlap.scan(..., experiment="checkout")`, with this experiment's column).
- **Health**: arm sizes against the plan, shares by day, and the other data checks.
- **Report**: the whole experiment on one sheet to print, with its CSV of every column. Each table by segment and each chart by day in Explore has its own.

`by=`, `trend=` and `interactions=` need `explore` among the parts. Arm sizes that do not fit the plan and checks to look into are named on top, whichever tabs you choose. `incr.dashboard.show(df, spec)` puts the same page in a notebook.

`trend=` picks the days to show: `cumulative` (everything up to each day), `daily` (each day alone) and `completed` (only units whose metric's window is over). The first two are shown unless you name others, and `completed` too when a window leaves users out; `trend=[]` shows none, and the page says why. In `symbols`, `$` goes before a number, `ms` after it, and `%` shows a share as a percentage. In place of data and spec, both take a finished result or a list of them, such as a look and the same call with `by=`; the page then names what it lacks, and the call that brings it.
