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
daily = daily.with_columns(
    active=pl.Series(rng.random(len(daily))) < chance, spent=rng.gamma(2, 3, len(daily))
)
daily = daily.filter(pl.col("active") | (pl.col("after") == 0)).drop("after")
```

</details>

```python
people = incr.Spec(
    arm="variant", control="control", unit="user_id", date="day", exposed="exposed_on"
)
incr.analyze(
    daily,
    people,
    metrics=[
        incr.mean(
            "spent", days=7, name="spent_in_week_1"
        ),  # the day of exposure and the 6 after it
        incr.mean("spent", band=(21, 28), name="spent_in_week_4"),  # days 21 to 27
        incr.retention("active", band=(7, 14)),  # active on any of days 7 to 13
        incr.retention("active", band=7, name="active_later"),  # on day 7 or any later day
    ],
)
```
```text
metric           arm        control  treatment  effect  effect_lower  effect_upper  p_value   finding
spent_in_week_1  treatment  12.9376  13.6515    0.0552  0.0137        0.0984        0.00871   higher
spent_in_week_4  treatment  2.3759   3.2586     0.3715  0.2318        0.5270        8.7e-09   higher
active           treatment  0.5566   0.6334     0.1379  0.0809        0.1984        7.87e-07  higher
active_later     treatment  0.8415   0.8997     0.0691  0.0438        0.0955        4.08e-08  higher
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

`days=7` and `band=(0, 7)` are one window, which a mean saves and prints as `days=7`. On a mean, a ratio and `incr.custom`, `band=0` is no window at all. `days=` counts each user's first days, `band=` from one day up to another, on a mean, a ratio and `incr.custom` as on retention. In `band=(a, b)` the second number is the first day left out: `band=(7, 14)` is days 7 to 13.

A user whose window is not over by the last day in the table is left out of that metric. With a window that ends, every user counted had the same number of days; `band=7` has no end, and who entered earlier had more days to come back. A note says so when more than one in ten is left out.

**Watch it develop, by calendar day**

```python
watched = incr.analyze(daily, people, metrics=[incr.mean("spent")], trend="cumulative").to_frame()
watched[["date", "control", "treatment", "effect_lower", "effect_upper", "finding"]].tail(2)
```
```text
shape: (2, 6)
┌────────────┬───────────┬───────────┬──────────────┬──────────────┬────────────┐
│ date       ┆ control   ┆ treatment ┆ effect_lower ┆ effect_upper ┆ finding    │
│ ---        ┆ ---       ┆ ---       ┆ ---          ┆ ---          ┆ ---        │
│ date       ┆ f64       ┆ f64       ┆ f64          ┆ f64          ┆ str        │
╞════════════╪═══════════╪═══════════╪══════════════╪══════════════╪════════════╡
│ 2025-03-30 ┆ 23.087177 ┆ 26.375784 ┆ 0.10596      ┆ 0.180129     ┆ monitoring │
│ 2025-03-31 ┆ 23.164282 ┆ 26.49633  ┆ 0.10736      ┆ 0.181531     ┆ monitoring │
└────────────┴───────────┴───────────┴──────────────┴──────────────┴────────────┘
```

For a chart with a line for each arm, `to_frame(detail="full")` has `control` and `treatment` with their intervals. For days since joining instead of calendar days, make one metric per day: `[incr.mean("spent", days=k, name=f"through day {k}") for k in range(1, 8)]`.

| `trend=` | A day's row uses |
|---|---|
| `"cumulative"` | everything up to that day |
| `"daily"` | that day's data alone |
| `"completed"` | everything up to that day, of the users whose window is over by then |

Under `"daily"`, a window that starts after the day of exposure is refused, as `band=21` is: use `"cumulative"` for it, or `"completed"` when it has an end.

Every such row reads `monitoring`: it is for watching and concludes nothing, because looking every day would find something by chance. To stop early, plan [looks](looks.md).

**Draw two lines by calendar day.** Both averages are in the table. In pandas `watched.plot(x="date", y=["control", "treatment"])` draws them; polars wants a row for each point:

```python
lines = watched.unpivot(
    ["control", "treatment"], index="date", variable_name="average", value_name="spent"
)
chart = lines.plot.line(x="date", y="spent", color="average")
```

With several treatment arms there is a row per day and arm, so filter to one `arm` first.

**Draw two lines by days since joining.** Count the metric over a window of every length; `days=1` is the day of exposure alone:

```python
windows = [incr.mean("spent", days=days, name=str(days)) for days in range(1, 8)]
since = incr.analyze(daily, people, metrics=windows).to_frame()
since = since.select(
    pl.col("metric").cast(pl.Int64).alias("days"),
    "control",
    "treatment",
    "effect_lower",
    "effect_upper",
)
since.tail(2)
```
```text
shape: (2, 5)
┌──────┬───────────┬───────────┬──────────────┬──────────────┐
│ days ┆ control   ┆ treatment ┆ effect_lower ┆ effect_upper │
│ ---  ┆ ---       ┆ ---       ┆ ---          ┆ ---          │
│ i64  ┆ f64       ┆ f64       ┆ f64          ┆ f64          │
╞══════╪═══════════╪═══════════╪══════════════╪══════════════╡
│ 6    ┆ 12.086526 ┆ 12.66359  ┆ 0.005669     ┆ 0.091581     │
│ 7    ┆ 12.937635 ┆ 13.65155  ┆ 0.013683     ┆ 0.098379     │
└──────┴───────────┴───────────┴──────────────┴──────────────┘
```

`since` draws like `watched`, with `days` in place of `date`. A user counts in a window only once it is over, so the long windows can rest on fewer users: leave out who joined in the last week to follow the same users along the line. The seven rows are one picture and no seven tests: decide on one window, named beforehand.

**Plan from the same table.** A baseline counts the users whose window is over by the last day, as the analysis does:

```python
baseline = incr.Baseline.from_data(
    daily,
    incr.mean("spent", days=7),
    arm="variant",
    control="control",
    unit="user_id",
    date="day",
    exposed="exposed_on",
)
baseline
```
```text
Baseline(mean=12.9376, sd=8.51657 (8.40167 measured), skewness=1.09815, pilot_units=1987)
```

Its mean is control's `spent_in_week_1` above.

```python
incr.sample_size(baseline, people.replace(metrics=[incr.mean("spent", days=7)]), lift=0.05)
```
```text
Plan(n_total=5716, n_control=2858, n_treatment=2858, lift=0.05 (+5%), power=0.8, alpha=0.05,
     alternative='two-sided', pilot_units=1987)
```

A table of days cannot give whole clusters yet: add up each user's days first, to one row per user, and plan from that.

**What the table must hold**

- **Every user who entered, at least once.** Days without activity may be left out: no row on a day counts as 0. But a user without any row is unknown to the table and is not counted. In a log of active days only, being active at all reads 100% against 100% where the truth is 50% against 61%, and `incr.mean` compares active users only. Add one row for each such user, on the day they entered, with 0 in the metric's column.
- **The days from the first exposure on.** Users who entered before the table begins are counted, and the days it lacks count as 0, which changes the averages and the effect. A note gives their number per arm.
- **A complete last day.** Drop today's rows if they are not all in.
- **Dates as dates.** A number is read as a count of days, so one beyond 100,000, such as `20250301` or the seconds since 1970, is refused; parse it first, in polars with `pl.col("day").cast(pl.String).str.to_date("%Y%m%d")`.
