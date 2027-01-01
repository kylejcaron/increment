# Planning: how many users, and how many days

A baseline says what the metric looks like today. Read it from past users, or type it.

| You know | Baseline |
|---|---|
| past users | `incr.Baseline.from_data(df, incr.mean("revenue", covariate="pre_revenue"))` |
| past users, a row per day | `incr.Baseline.from_data(daily, incr.mean("spent", days=7), arm="variant", control="control", unit="user_id", date="day", exposed="exposed_on")`, as in [days](days.md) |
| a rate | `incr.Baseline.conversion(0.10)` |
| an average and its spread | `incr.Baseline.mean(20, 20)` |
| two averages, for a ratio | `incr.Baseline.ratio(numerator_mean=16.2, denominator_mean=1.2, numerator_sd=17, denominator_sd=1.1, correlation=0.6)` |

```python
incr.sample_size(incr.Baseline.from_data(df, incr.mean("revenue")), lift=0.03)
incr.sample_size(
    incr.Baseline.from_data(df, incr.mean("revenue", covariate="pre_revenue")), lift=0.03
)
incr.sample_size(
    incr.Baseline.mean(20, 20), diff=1.0, allocation={"control": 0.8, "treatment": 0.2}, power=0.9
)
```
```text
Plan(n_total=37142, n_control=18571, n_treatment=18571, lift=0.03 (+3%), power=0.8, alpha=0.05,
     alternative='two-sided', pilot_units=20000)
Plan(n_total=27800, n_control=13900, n_treatment=13900, lift=0.03 (+3%), power=0.8, alpha=0.05,
     alternative='two-sided', pilot_units=20000)
Plan(n_total=27985, n_control=22388, n_treatment=5597, lift=0.05 (+5%), power=0.9, alpha=0.05,
     alternative='two-sided')
```

`n_total` counts every arm. `sample_size` takes `lift=`, or `diff=` in the metric's units; `power` takes that and `n_control=`, or `n_total=` for all arms together; `mde` takes a size alone. A metric with a margin needs no `lift=`: without one, the plan is for a change that has no effect, to be shown no worse. For a guardrail, `incr.mde` gives the largest harm that still passes as often as asked, where `better=` says which way is a harm.

**What a plan rests on.** An increase is planned as one that multiplies every value, so that the spread grows with it; a decrease keeps today's spread. Read from data, the spread of a mean is raised a little for what a pilot cannot know, and a rate is taken as measured. A plan prints how many users it rests on (`pilot_units=`). It carries the note `small_pilot` when they are too few, or when a few of them hold most of the value, and `plan.notes` says between which sizes the right one lies. With `missing="skip"` a plan counts everyone you enroll, and `eligible_control=` those with a value. A plan counts the t of the test the analysis runs, so a plan of a few users an arm is as large as that test needs: +30% on an average of 20 with a spread of 2 takes 4 users an arm.

**The metric in its plan.** With a spec, the size is for the test the metric will get there. Without a metric in the spec every plan uses the plain `alpha`: name the primaries and the arms, or a small test of several arms is planned too small.

```python
half = incr.Randomized(allocation={"control": 0.5, "treatment": 0.5})
spec = incr.Spec(
    control="control",
    arm="variant",
    design=half,
    metrics=[
        incr.mean("revenue", role="primary", better="higher"),
        incr.conversion("purchased", role="primary", better="higher"),
        incr.conversion("refunded", role="guardrail", better="lower", margin_diff=0.01),
    ],
)
incr.sample_size(
    incr.Baseline.from_data(df, incr.mean("revenue")), spec, metric="revenue", lift=0.03
)  # shares alpha
incr.sample_size(incr.Baseline.conversion(0.031), spec, metric="refunded")  # to show it is no worse
```
```text
Plan(n_total=44980, n_control=22490, n_treatment=22490, lift=0.03 (+3%), power=0.8, alpha=0.025,
     alternative='two-sided', pilot_units=20000)
Plan(n_total=7516, n_control=3758, n_treatment=3758, lift=0.0 (no true effect), diff=0.0,
     margin_diff=0.01, power=0.8004, alpha=0.05, alternative='less')
```

**Whole stores.** When stores are assigned, name the arms and the cluster, so that the pilot shows how much stores differ:

```python
store = pl.col("user_id") % 40
stores = df.with_columns(
    store=store,
    variant=pl.when(store < 20).then(pl.lit("control")).otherwise(pl.lit("treatment")),
    revenue=pl.col("revenue") + (store * 7 % 20) * 0.4,  # some stores sell more than others
)
by_store = incr.Randomized(cluster="store")
pilot = incr.Baseline.from_data(
    stores, incr.mean("revenue"), arm="variant", control="control", design=by_store
)
pilot
incr.sample_size(pilot, lift=0.05)
```
```text
Baseline(mean=20.5639, sd=20.2205 (17.1801 measured), cluster_size=500, icc=0.0195124,
         pilot_clusters=20)
Plan(n_total=138854, n_control=69427, n_treatment=69427, lift=0.05 (+5%), power=0.8, alpha=0.05,
     alternative='two-sided', clusters_control=139, clusters_treatment=139, pilot_clusters=20,
     notes=['small_pilot'])
```

`icc` says how alike the users of one store are; what counts is the number of stores, more than of users. With few stores in the pilot the answer is rough. It more often asks for too many than for too few, because the spread is raised for what a small pilot cannot know. A plan from fewer than 30 stores carries the note `small_pilot`, and `plan.notes` says how far off it can be. No plan of whole stores counts a [covariate](covariates.md) yet: with last month's spend in the analysis, a test of stores can find smaller effects than its plan says. Do not give up a test for its plan alone.

The refund guardrail is sized for the test of the difference; the same loss written as a `margin_lift=` is another test with another size, and a plan with `margin_diff=` shows its effect as `diff` too, in the metric's units.

**A monitored experiment.** With looks in the spec you get two sizes: the most you may need, and what you will need on average because you may stop early.

```python
monitored = spec.replace(
    unit="user_id",
    exposed="enrolled_on",
    metrics=[incr.mean("revenue", role="primary", better="higher")],
    sequential=incr.Sequential(method="asymptotic", looks=14),
)
sized = incr.sample_size(
    incr.Baseline.from_data(df, incr.mean("revenue")), monitored, metric="revenue", lift=0.03
)
sized
monitored = monitored.replace(sequential=sized.sequential)  # tuned to that size: declare this one
```
```text
Plan(n_total=65350 at most, n_expected=43138 on average, n_control=32675, n_treatment=32675,
     lift=0.03 (+3%), power=0.8, alpha=0.05, alternative='two-sided',
     sequential=incr.Sequential(method='asymptotic', expected_units=65350, looks=14),
     pilot_units=20000)
```

Without looks the same question took 37,142 users: monitoring costs three quarters more at worst, and a sixth on average. That average holds if the lift is the one you asked about; without any lift you run almost to the end. In simulated experiments, plans for 80% power had 79 to 81% when the lift multiplies every value. Plans are larger than needed when an increase adds the same to everyone (they had 85% at +10%, 92% at +30%) or a decrease multiplies (85% at -10%).

`method="exact"` costs far more users. For +10% on a 10% rate:

| | At most | On average |
|---|---|---|
| one test at the end | 29,534 | 29,534 |
| looks, `"asymptotic"` | 51,884 | 34,249 |
| looks, `"exact"`, `baseline_rate=0.1` | 118,926 | 85,356 |
| looks, `"exact"` | 144,082 | 107,489 |

With several treatment arms each is compared with control at its part of `alpha`. `n_expected` counts the users of all arms until one comparison stops; the other arms may run on.

| What else it depends on | On a typed baseline |
|---|---|
| a covariate | `rho=`, its correlation with the metric |
| whole clusters | `cluster_size=`, `icc=`, `cluster_size_cv=` |
| only some users can react, or have a value | `eligible=`, their share |
| only some take it up | `uptake=`, the share moved by the encouragement |
| a category taken out | `absorbed=`, the share of the variance between its levels |
| skewed values, for looks at arms of unequal size | `skewness=`, of the users' values |

`set_by='error'` in a plan means that the size is set by how well control's average must be known for a lift to be shown at all, not by the power. `set_by='counts'` means that the event is so rare that it can be analyzed only once every count is large.

Percentiles are planned from data only. Two segments: [segments](segments.md). Stores that take turns: [switchbacks](switchbacks.md).

## How many days

How long will it take? Give the plan the traffic: how many users new to the experiment come in a week.

```python
typed = incr.Traffic.weekly(7_000)  # users new to the experiment each week, not visits
incr.sample_size(incr.Baseline.mean(20, 20), lift=0.05, traffic=typed)
```
```text
Plan(n_total=13192, n_control=6596, n_treatment=6596, lift=0.05 (+5%), power=0.8, alpha=0.05,
     alternative='two-sided', days=14, notes=['window_not_counted'])
```

`days` is the length of the whole experiment. A test that is read once runs for whole weeks, as weekdays differ, so the 14 days here are two weeks, and users enter on all of them. The note `window_not_counted` says that the days count no window of a metric, as nothing the plan was given has one: if each user is measured for k days from entry, give a spec whose metric has `days=k`, as below.

A typed week is spread evenly over its days. With 5,000 new users on each weekday and 3,000 on each day of the weekend, type `incr.Traffic.weekly(5 * 5_000 + 2 * 3_000)`.

**A metric measured over days.** Say so in the metric, and the last user to enter gets those days:

```python
windowed = incr.Spec(metrics=[incr.mean("revenue", days=7, role="primary", better="higher")])
incr.sample_size(incr.Baseline.mean(20, 20), windowed, lift=0.05, traffic=typed)
incr.mde(incr.Baseline.mean(20, 20), windowed, traffic=typed, weeks=3)  # what can three weeks find?
```
```text
Plan(n_total=13192, n_control=6596, n_treatment=6596, lift=0.05 (+5%), power=0.8, alpha=0.05,
     alternative='two-sided', days=21 (15 to enter, 6 for the last window))
Plan(n_total=15000, n_control=7500, n_treatment=7500, lift=0.0468 (+4.682%), power=0.8, alpha=0.05,
     alternative='two-sided', days=21 (15 to enter, 6 for the last window))
```

Users enter on the first `entry_days` days, printed as "to enter", and the rest of `days` waits for the window of the last of them: `days=7` adds 6 days, `band=7` adds 7, and `band=(21, 28)` adds 27. Entry may stop sooner, once the planned users are in. `weeks=`, on `incr.power` and `incr.mde`, is the whole length in place of a size, and the users who enter in time are divided among the arms.

**Several metrics.** Each is planned alone, so take the longest of their plans. Passing two is less likely than the power of either.

**With looks**, here the monitored plan of above:

```python
incr.sample_size(
    incr.Baseline.from_data(df, incr.mean("revenue")),
    monitored,
    metric="revenue",
    lift=0.03,
    traffic=typed,
)
```
```text
Plan(n_total=65350 at most, n_expected=43138 on average, n_control=32675, n_treatment=32675,
     lift=0.03 (+3%), power=0.8, alpha=0.05, alternative='two-sided', days=66 at most,
     days_expected=44 on average,
     sequential=incr.Sequential(method='asymptotic', expected_units=65350, looks=14),
     pilot_units=20000, notes=['window_not_counted'])
```

`days_expected` is how long the experiment takes on average, if the lift is the one you asked about. With looks neither number is rounded to weeks, as a look may stop on any day.

**Read the traffic from past visits.** Use a table with a row each time a user came to where the experiment will enroll them: views of the page that changes, checkouts started, sign-ups. A user who comes back is not new to the experiment, so each user counts on the first day they came.

```python
from datetime import date, timedelta

visits = pl.concat(
    [  # every user comes on the day they enrolled, and again a week later
        df.select("user_id", visited_on="enrolled_on"),
        df.select("user_id", visited_on=pl.col("enrolled_on") + timedelta(days=7)),
    ]
)
today = date(2025, 3, 27)
visits = visits.filter(pl.col("visited_on") < today)  # up to yesterday: today is not over
traffic = incr.Traffic.from_data(visits, unit="user_id", date="visited_on")
traffic
incr.sample_size(incr.Baseline.mean(20, 20), windowed, lift=0.05, traffic=traffic)
```
```text
Traffic(days=26, units=20000)
Plan(n_total=13192, n_control=6596, n_treatment=6596, lift=0.05 (+5%), power=0.8, alpha=0.05,
     alternative='two-sided', days=21 (15 to enter, 6 for the last window))
```

From day 8 to day 20 of this table, 2,000 users visit each day and 1,000 of them are new. Typed, that is `incr.Traffic.weekly(7_000)`, not the 14,000 who visit in a week. Where users return, the new ones are fewer every week, so a number taken from the first week says too few days.

The table may be in a [warehouse](warehouse.md): give `from_data` the table of events as it is there. A baseline read from an `incr.Exposures` brings the windows of its measures with it, and a typed one knows none: where your data will come from a warehouse, take the baseline from the `incr.Exposures`, or the wait is not counted.

| You know | Traffic |
|---|---|
| a part of the traffic is enrolled | `enrolled=0.2`; from an assignment, `enrollment_bps / 10_000` |
| the part is raised | `enrolled={1: 0.05, 8: 0.5}`: 5% for a week, half from day 8 |
| the table holds a part of the traffic | `holds=0.1`, such as the exposures of an earlier experiment that enrolled a tenth by a hash, the same tenth on every day read |

- A plan that needs more days than the table holds is refused, as nothing is projected: read a longer table. Where none is kept that long, type a rate, `incr.Traffic.weekly(<the new users of the last whole week read>)`. Where users return, it says too few days.
- End the table with yesterday, as the example does: a last day that is cut short counts as a whole day with too few users, and a plan that ends on it is refused or comes out short. Start it where the steady log starts, and look at `days=`: one stray row from months before stretches the log, and the plan's days with it.
- Times count on their day in UTC. Beside a log read with `utc_offset=-5`, take five hours off the times of the traffic table first, so that both count the same days.
- With `eligible=`, read the events where users are assigned, not where the trigger fires. The days from there to the trigger [are not counted](../limitations.md), and a plan from such a log says so with the note `trigger_delay_not_counted`.
- A plan waits for the windows of the metric it sizes and of the spec's primaries and guardrails, also a window that a measure has in the log its baseline was read from. Read once, a secondary's window is not waited for. With looks, every metric of the spec is waited for, secondaries too, as a look leaves out a user who still misses one. An encouragement's `uptake_days=` is waited for as well: in a warehouse log also when read once, in a table of days with looks, and for a typed baseline in both cases, as it may be for a log.

**Why a plan for two weeks is not the plan for eight.** The users who come often enter an experiment first. So the users of a two-week run buy more than those of an eight-week run: the numbers a plan starts from depend on how long it runs, and so do its size and what it can find.

A baseline read from a table with a row per user and day, or from an `incr.Exposures`, holds each whole week of its past table, up to 12. With `traffic=` the plan rests on a week of it. Here is a made-up past of eight weeks, in which the users who come often also buy more:

```python
often = rng.gamma(0.3, 0.05 / 0.3, 100_000)  # each user's chance to come on a day
came = rng.exponential(1 / often)  # days until the first visit
often, came = often[came < 56], came[came < 56].astype(int)
past = pl.DataFrame(
    {
        "user_id": np.arange(len(came)),
        "entered": came,
        "bought": rng.random(len(came)) < 0.05 + often,
    }
).with_columns(day=pl.lit(date(2025, 1, 6)) + pl.duration(days="entered"))
past = past.with_columns(exposed_on="day")

baseline = incr.Baseline.from_data(
    past, incr.conversion("bought", days=7), unit="user_id", date="day", exposed="exposed_on"
)
weekly = incr.Traffic.weekly(20_000)
incr.sample_size(baseline, lift=0.05, traffic=weekly)
[round(incr.mde(baseline, traffic=weekly, weeks=w).lift, 3) for w in range(1, 9)]  # by length
```
```text
Plan(n_total=68482, n_control=34241, n_treatment=34241, lift=0.05 (+5%), power=0.8, alpha=0.05,
     alternative='two-sided',
     days=35 (29 to enter, 6 for the last window; baseline of week 5: rate 0.158),
     pilot_units=40959)
[0.188, 0.076, 0.059, 0.051, 0.045, 0.042, 0.039, 0.036]
```

`sample_size` takes the first week, counted up, whose own users have the power and are as many as the size. `power` and `mde` take the week the run lasts. The plan prints that week and its numbers inside `days`, as `baseline of week 5: rate 0.158` above. A run of the size found reads back with `n_total=` or `weeks=` alike.

- A past table shorter than the plan, or a week with too few users, gives the nearest week that can be read, with the note `baseline_span`.
- For a metric with a window, weeks stop at the last day on which every column of the metric has a value, as where revenue arrives some days late.
- If the traffic begins on another day than the baseline, the note `different_start` says so. That is expected when a past table, such as last quarter's or an earlier experiment's control, meets recent visits: each week then pairs users of other days, and a season is not corrected. It is a mistake when one of the two tables was filtered to another day than the other.
- A metric with `missing="skip"` or `covariate_missing="mean"` has no weeks and plans on the whole table. So do clusters, encouragements, percentiles, several covariates, a category, a typed baseline and a summary. So does a table of days that begins after some users entered (note `table_starts_late`), and a baseline whose numbers you changed with `dataclasses.replace`.
- A plan without `traffic=` rests on the whole table, and can be [far off](../limitations.md). Give `traffic=`, or read the past users of as many weeks as the run.
