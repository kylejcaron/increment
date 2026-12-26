# Days: windows, retention and watching

With one row per user and day, name the day and the day of exposure. Days count from each user's own exposure, which is day 0; the time of day is ignored.

<details>
<summary>The example: <code>daily</code>, 4,000 users with a row for every day they were active</summary>

```python
people = df.head(4000).select("user_id", "variant", exposed_on=pl.col("enrolled_on"))
daily = people.join(pl.DataFrame({"after": range(28)}), how="cross").with_columns(
    day=pl.col("exposed_on") + pl.duration(days=pl.col("after")),
)
chance = 0.30 / (1 + daily["after"] / 6) + 0.02 * (daily["variant"] == "treatment")
daily = daily.with_columns(active=pl.Series(rng.random(len(daily))) < chance, spent=rng.gamma(2, 3, len(daily)))
daily = daily.filter(pl.col("active") | (pl.col("after") == 0)).drop("after")
```

</details>

```python
people = incr.Spec(arm="variant", control="control", unit="user_id", date="day", exposed="exposed_on")
incr.analyze(daily, people, metrics=[
    incr.mean("spent", days=7, name="spent_in_week_1"),     # the day of exposure and the 6 after it
    incr.retention("active", band=(7, 14)),                 # active on any of days 7 to 13
    incr.retention("active", band=7, name="active_later"),  # on day 7 or any later day
])
```
```text
metric           arm        control  treatment  effect  effect_lower  effect_upper  scale  confidence  p_value   finding  reason
spent_in_week_1  treatment  12.9376  13.6515    0.0552  0.0137        0.0984        lift   0.95        0.00871   higher   null
active           treatment  0.5566   0.6334     0.1379  0.0769        0.2143        lift   0.95        5.52e-06  higher   null
active_later     treatment  0.8415   0.8997     0.0691  0.0426        0.1014        lift   0.95        9.51e-06  higher   null
```

A user whose window is not over by the last day in the table is left out of that metric. With a window that ends, every user counted had the same number of days; `band=7` has no end, and who entered earlier had more days to come back. A note says so when more than one in ten is left out.

**Watch it develop**

```python
incr.analyze(daily, people, metrics=[incr.mean("spent")], trend="cumulative").to_frame()[["date", "effect", "effect_lower", "effect_upper", "finding"]].tail(2)
```
```text
shape: (2, 5)
┌────────────┬──────────┬──────────────┬──────────────┬────────────┐
│ date       ┆ effect   ┆ effect_lower ┆ effect_upper ┆ finding    │
│ ---        ┆ ---      ┆ ---          ┆ ---          ┆ ---        │
│ date       ┆ f64      ┆ f64          ┆ f64          ┆ str        │
╞════════════╪══════════╪══════════════╪══════════════╪════════════╡
│ 2025-03-30 ┆ 0.142443 ┆ 0.10596      ┆ 0.180129     ┆ monitoring │
│ 2025-03-31 ┆ 0.143844 ┆ 0.10736      ┆ 0.181531     ┆ monitoring │
└────────────┴──────────┴──────────────┴──────────────┴────────────┘
```

| `trend=` | A day's row uses |
|---|---|
| `"cumulative"` | everything up to that day |
| `"daily"` | that day's data alone |
| `"completed"` | everything up to that day, of the users whose window is over by then |

Every such row reads `monitoring`: it is for watching and concludes nothing, because looking every day would find something by chance. To stop early, plan [looks](looks.md).

**What the table must hold**

- **Every user who entered, at least once.** Days without activity may be left out: no row on a day counts as 0. But a user without any row is unknown to the table and is not counted. In a log of active days only, being active at all reads 100% against 100% where the truth is 50% against 61%, and `incr.mean` compares active users only. Add one row for each such user, on the day they entered, with 0 in the metric's column.
- **The days from the first exposure on.** Users who entered before the table begins are counted, and the days it lacks count as 0, which changes the averages and the effect. A note gives their number per arm.
- **A complete last day.** Drop today's rows if they are not all in.
- **Dates as dates.** A number is read as a count of days, so one beyond 100,000, such as `20250301` or the seconds since 1970, is refused; parse it first, in polars with `pl.col("day").cast(pl.String).str.to_date("%Y%m%d")`.
