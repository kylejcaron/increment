# Saved formats

This was a page about 0.1. What replaces it is in [Keep and share results](../guides/store.md).

Code written for 0.1: [moving from 0.1](../moving.md).

## What a warehouse result keeps of its measures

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
