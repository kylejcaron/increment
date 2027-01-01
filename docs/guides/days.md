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

A plan counts that wait when it is given the traffic: [how many days](planning.md#how-many-days). [A look](looks.md) leaves out a user who misses any metric, so a plan with looks waits for every metric's window, secondaries too; read once, it does not wait for a secondary's.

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

**Does the effect fade?** Count the metric in each week since entering, over the same users: those who entered at least four weeks before the table ends.

```python
ended = pl.col("day").max() - pl.duration(days=27)
aged = daily.filter(pl.col("exposed_on") <= ended)  # who entered by then has had 28 days
weeks = [incr.mean("spent", band=(7 * k, 7 * k + 7), name=f"week {k + 1}") for k in range(4)]
by_week = incr.analyze(aged, people, metrics=weeks).to_frame("full")
by_week[["metric", "n_control", "n_treatment", "diff", "effect", "effect_lower", "effect_upper"]]
```
```text
shape: (4, 7)
┌────────┬───────────┬─────────────┬──────────┬──────────┬──────────────┬──────────────┐
│ metric ┆ n_control ┆ n_treatment ┆ diff     ┆ effect   ┆ effect_lower ┆ effect_upper │
│ ---    ┆ ---       ┆ ---         ┆ ---      ┆ ---      ┆ ---          ┆ ---          │
│ str    ┆ i64       ┆ i64         ┆ f64      ┆ f64      ┆ f64          ┆ f64          │
╞════════╪═══════════╪═════════════╪══════════╪══════════╪══════════════╪══════════════╡
│ week 1 ┆ 1987      ┆ 2013        ┆ 0.713914 ┆ 0.055181 ┆ 0.013683     ┆ 0.098379     │
│ week 2 ┆ 1987      ┆ 2013        ┆ 0.794694 ┆ 0.172767 ┆ 0.084713     ┆ 0.267969     │
│ week 3 ┆ 1987      ┆ 2013        ┆ 0.940811 ┆ 0.2894   ┆ 0.172588     ┆ 0.417849     │
│ week 4 ┆ 1987      ┆ 2013        ┆ 0.882629 ┆ 0.371487 ┆ 0.231828     ┆ 0.52698      │
└────────┴───────────┴─────────────┴──────────┴──────────┴──────────────┴──────────────┘
```

Here every user's four weeks are over, so `aged` keeps all 4,000. Without the filter each week counts only the users whose week is over, so the rows count different users and can show a change that is not there; a note says how many are left out when more than one in ten is.

The weeks have no role and decide nothing; read them as a picture. Whether the effect changed is a test of the last week against the first, on a table with each user's two weeks and the day each entered:

```python
age = (pl.col("day") - pl.col("exposed_on")).dt.total_days()
both = (
    aged.group_by("user_id", "variant", "exposed_on")
    .agg(
        week_1=pl.col("spent").filter(age.is_between(0, 6)).sum(),
        week_4=pl.col("spent").filter(age.is_between(21, 27)).sum(),
    )
    .with_columns(change=pl.col("week_4") - pl.col("week_1"))
)
lift_and_amount = [incr.ratio("week_4", "week_1"), incr.mean("change")]
incr.analyze(
    both,
    arm="variant",
    control="control",
    unit="user_id",
    exposed="exposed_on",
    design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
    metrics=lift_and_amount,
)
```
```text
metric         arm        control   treatment  effect  effect_lower  effect_upper  scale  p_value  finding       reason
week_4/week_1  treatment  0.1836    0.2387     0.2998  0.1595        0.4569        lift   6.9e-06  higher        null
change         treatment  -10.5617  -10.3930   0.1687  -0.4400       0.7774        diff   0.587    inconclusive  nonpositive_mean
95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
arm sizes: consistent with each unit drawn on its own at these shares
nonpositive_mean: there is no estimate of the lift, because an arm's mean is zero or below or nobody in control converted
```

- **The ratio** says whether the lift changed: its effect is (1 + the lift of week 4) / (1 + the lift of week 1) − 1.
- **The difference** says whether the amount the treatment adds changed: its effect is week 4's `diff` less week 1's, here 0.8826 − 0.7139 = 0.1687.
- **The two rows answer two questions;** choose before looking. The ratio asks whether the percentage fades, the difference whether the amount added fades. Where one clearly moves and the other stays near zero with a narrow interval, the baseline probably moved, and the effect kept its percentage or its amount: with a baseline that falls as users age, as here, a constant amount reads as a growing lift. Neither row is the judge of the other.

The day of entry and the planned split let arms that entered at different times be found; keep both.

From a warehouse, measure each week: `incr.measure.total(payments, "amount", days=7)` and `incr.measure.total(payments, "amount", band=(21, 28))`. `incr.ratio("spend_week_4", "spend_week_1")` then counts on both sides the users whose fourth week is over. For the difference, `data.units(plan)` of that call has a column for each week: subtract the two and analyze the table with `incr.mean("change", missing="skip")`. The weekly rows count every user whose own week is over; for the same users in every row, set `end=` 27 days before `observed_through`.

- **Wrong alarms.** In simulated experiments where nothing changed, where 5% is promised, the ratio read `higher` or `lower` in about 6% with 60 users an arm and near 5% with 400, for counts; for amounts, with 60 users most such rows show no interval, and those that do are wrong clearly more often than promised; with 400, 6% to 8% were wrong ([limitations](../limitations.md#days-and-windows)). With few users and most at zero the row reads `unavailable`, with its reason: wait for more users.
- **Users who entered together.** When everyone entered within a few days, as here, the weeks since entering are weeks of the calendar too: a sale in the fourth week that changes the effect reads as a change with age. With 10,000 users entering within three days, an effect of 20% in the second calendar week against 5% in the others, and nothing changing with age, the ratio read `higher` in 198 of 200 experiments. Entry over several weeks weakens this and does not remove it: compare users who entered in different weeks.
- **Looks.** Every metric of a plan waits for its longest window; read a fade in a call without `sequential=`.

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
Baseline(mean=12.9376, sd=8.51657 (8.40167 measured), skewness=1.09815, pilot_units=1987, weeks=1)
```

Its mean is control's `spent_in_week_1` above.

```python
incr.sample_size(baseline, people.replace(metrics=[incr.mean("spent", days=7)]), lift=0.05)
```
```text
Plan(n_total=5718, n_control=2859, n_treatment=2859, lift=0.05 (+5%), power=0.8, alpha=0.05,
     alternative='two-sided', pilot_units=1987)
```

A table of days cannot give whole clusters yet. Leave out the users whose window is not over, add up each other user's days in the window to one row, and plan from that table, without `days=`.

**What the table must hold**

- **Every user who entered, at least once.** Days without activity may be left out: no row on a day counts as 0. But a user without any row is unknown to the table and is not counted. In a log of active days only, being active at all reads 100% against 100% where the truth is 50% against 61%, and `incr.mean` compares active users only. Add one row for each such user, on the day they entered, with 0 in the metric's column. A plan with `traffic=` reads the table [week by week](planning.md#how-many-days), and there a user with no row by a week's end counts as 0 in that week.
- **The days from the first exposure on.** Users who entered before the table begins are counted, and the days it lacks count as 0, which changes the averages and the effect. A note gives their number per arm, in a result and in every plan from a baseline of such a table, which then has no weeks.
- **A complete last day.** Drop today's rows if they are not all in.
- **Dates as dates.** A number is read as a count of days, so one beyond 100,000, such as `20250301` or the seconds since 1970, is refused; parse it first, in polars with `pl.col("day").cast(pl.String).str.to_date("%Y%m%d")`.
