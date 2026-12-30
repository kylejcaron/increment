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

**What a saved result keeps of a warehouse measure**

For a result read from an `incr.Exposures`, `result.provenance["measures"]` says what each measure counts. It is a JSON text with sorted keys, and it is saved and loaded with the result:

```json
{"spend": {"days": 7, "kind": "total"}, "spend_before": {"kind": "total", "pre_days": 7}}
```

Each measure has `kind`, the name of its function in `incr.measure`, and at most one of these:

|Key|For a measure of|Value|
|---|---|---|
|`days`|rows from the day of exposure on|the number of days, or `null` for no end|
|`band`|rows from a later day on|`[first, after]`: the first day read and the first left out, or `null` for no end|
|`pre_days`|rows before exposure|the number of days, or `null` for no limit, as in `latest`|

`latest(..., ever=True)` reads the whole table and has `kind` alone. Table names, columns and `where=` are not saved. A result of a dataframe or a table, and one analysed from `incr.summarize(<an Exposures>)`, has no `measures` key.

**It changed since yesterday**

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

**One page to send around**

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
    parts=["answer", "results", "segments"],
    symbols={"Revenue per visitor": "$"},
)
```

The file opens anywhere and loads nothing from the network. Without `parts=` it has everything: the answer first, then the effects, the segments, the days when the data has them, the data checks, and every table as CSV. `incr.dashboard.show(df, spec)` puts the same page in a notebook. What it lacks, such as a percentile by segment, is named at its end, in the part `"about"`; `about={"Owner": "kyle"}` adds lines of your own there. Arm sizes that do not fit the plan are said on top whichever parts you name.

`trend=` picks the rows by day: `("cumulative", "daily")` unless you say otherwise. In `symbols`, `$` goes before a number, `ms` after it, and `%` shows a share as a percentage. In place of data and spec, both take a finished result or a list of them, such as a look and the same call with `by=`; the page then names what it lacks, and the call that brings it.
