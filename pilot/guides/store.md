# Keep and share results

One result is a file: `result.save(path)`, `incr.load(path)`. To keep every run of an experiment with what was decided, use a store: a folder, or a schema of your warehouse with `incr.Store(con, schema="experiments")`.

```python
half = incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}, scheme="independent")
spec = incr.Spec(arm="variant", control="control", design=half, metrics=[incr.mean("revenue", role="primary", better="higher")])
store = incr.Store("results/")
_ = store.save(incr.analyze(df.head(2_000), spec), "checkout", run="week 1")
_ = store.save(incr.analyze(df, spec), "checkout", run="final", decided="shipped to everyone", decided_by="kyle")
store.runs("checkout").drop("experiment", "saved")
store.history("checkout", metric="revenue").select("run", "effect", "effect_lower", "effect_upper", "finding")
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

**One page to send around**

```python
incr.dashboard.html(
    df, spec, path="checkout.html", by=["country"], title="New checkout",
    symbols={"revenue": "$"}, about={"Owner": "kyle", "Started": "2025-03-01"},
)
```

The file opens anywhere and loads nothing from the network. It has the answer first, then the effects, the segments, the days when the data has them, the data checks, and every table as CSV. `incr.dashboard.show(df, spec)` puts the same page in a notebook. Metrics without rows by segment or by day, such as a percentile, are named at its end.

`trend=` picks the rows by day: `("cumulative", "daily")` unless you say otherwise. In `symbols`, `$` goes before a number, `ms` after it, and `%` shows a share as a percentage. In place of data and spec, both take a finished result or a list of them, such as a look and the same call with `by=`; the page then names what it lacks, and the call that brings it.
