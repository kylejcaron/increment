# Planning: how many users

A baseline says what the metric looks like today. Read it from past users, or type it.

| You know | Baseline |
|---|---|
| past users | `incr.Baseline.from_data(df, incr.mean("revenue", covariate="pre_revenue"))` |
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
Plan(n_total=37140, n_control=18570, n_treatment=18570, lift=0.03 (+3%), power=0.8, alpha=0.05,
     alternative='two-sided', pilot_units=20000)
Plan(n_total=27798, n_control=13899, n_treatment=13899, lift=0.03 (+3%), power=0.8, alpha=0.05,
     alternative='two-sided', pilot_units=20000)
Plan(n_total=27980, n_control=22384, n_treatment=5596, lift=0.05 (+5%), power=0.9, alpha=0.05,
     alternative='two-sided')
```

`n_total` counts every arm. `sample_size` takes `lift=`, or `diff=` in the metric's units; `power` takes that and `n_control=`, or `n_total=` for all arms together; `mde` takes a size alone. A metric with a margin needs no `lift=`: without one, the plan is for a change that has no effect, to be shown no worse.

**What a plan rests on.** An increase is planned as one that multiplies every value, so that the spread grows with it; a decrease keeps today's spread. Read from data, the spread of a mean is raised a little for what a pilot cannot know, and a rate is taken as measured. A plan prints how many users it rests on (`pilot_units=`). It carries the note `small_pilot` when they are too few, or when a few of them hold most of the value, and `plan.notes` says between which sizes the right one lies. With `missing="skip"` a plan counts everyone you enroll, and `eligible_control=` those with a value.

**The metric in its plan.** With a spec, the size is for the test the metric will get there:

```python
half = incr.Randomized(allocation={"control": 0.5, "treatment": 0.5})
spec = incr.Spec(
    control="control",
    arm="variant",
    design=half,
    metrics=[
        incr.mean("revenue", role="primary", better="higher"),
        incr.conversion("purchased", role="primary", better="higher"),
        incr.conversion("refunded", role="guardrail", better="lower", margin_lift=0.30),
    ],
)
incr.sample_size(
    incr.Baseline.from_data(df, incr.mean("revenue")), spec, metric="revenue", lift=0.03
)  # shares alpha
incr.sample_size(incr.Baseline.conversion(0.031), spec, metric="refunded")  # to show it is no worse
```
```text
Plan(n_total=44976, n_control=22488, n_treatment=22488, lift=0.03 (+3%), power=0.8, alpha=0.025,
     alternative='two-sided', pilot_units=20000)
Plan(n_total=11346, n_control=5673, n_treatment=5673, lift=0.0 (no true effect), margin_lift=0.3,
     power=0.8001, alpha=0.05, alternative='less')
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

`icc` says how alike the users of one store are; what counts is the number of stores, more than of users. With few stores in the pilot the answer is rough. It more often asks for too many than for too few, because the spread is raised for what a small pilot cannot know. A plan from fewer than 30 stores carries the note `small_pilot`, and `plan.notes` says how far off it can be.

A guardrail with `margin_diff=` cannot be sized yet. The analysis tests it at any size; only the planning is missing. Do not size it as the `margin_lift=` that equals it: that is another test, and for refunds of 3.1% with one point to spare it asks for nearly twice the users needed.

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

Without looks the same question took 37,140 users: monitoring costs three quarters more at worst, and a sixth on average. That average holds if the lift is the one you asked about; without any lift you run almost to the end. In simulated experiments, plans for 80% power had 79 to 81% when the lift multiplies every value. Plans are larger than needed when an increase adds the same to everyone (they had 85% at +10%, 92% at +30%) or a decrease multiplies (85% at -10%).

`method="exact"` costs far more users. For +10% on a 10% rate:

| | At most | On average |
|---|---|---|
| one test at the end | 29,534 | 29,534 |
| looks, `"asymptotic"` | 51,884 | 34,249 |
| looks, `"exact"`, `baseline_rate=0.1` | 118,926 | 85,356 |
| looks, `"exact"` | 144,082 | 107,489 |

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

Give the plan the traffic: how many users new to the experiment come in each week. The plan then says how many days the experiment takes.

```python
import increment as incr

typed = incr.Traffic.weekly(7_000)  # new users each week, not visits
incr.sample_size(incr.Baseline.mean(20, 20), lift=0.05, traffic=typed)
```
```text
Plan(n_total=13190, n_control=6595, n_treatment=6595, lift=0.05 (+5%), power=0.8, alpha=0.05,
     alternative='two-sided', days=14, entry_days=14)
```

`days` is the whole experiment in whole weeks, and `entry_days` are the days on which users enter. `weeks=` on `incr.power` and `incr.mde` gives the users who enter in that many weeks instead of a size.

A table of visits gives the same traffic. Each user counts on the first day they came, so one who comes back is not new again:

```python
import increment as incr
import polars as pl
from datetime import date

visits = pl.DataFrame(
    {
        "user_id": range(21_000),
        "visited_on": pl.date_range(date(2025, 3, 1), date(2025, 3, 21), eager=True)
        .repeat_by(1000)
        .explode(),
    }
)
traffic = incr.Traffic.from_data(visits, unit="user_id", date="visited_on")
incr.sample_size(incr.Baseline.mean(20, 20), lift=0.05, traffic=traffic)
```
```text
Plan(n_total=13190, n_control=6595, n_treatment=6595, lift=0.05 (+5%), power=0.8, alpha=0.05,
     alternative='two-sided', days=14, entry_days=14)
```

A plan that needs more days than the table holds is refused, and the refusal says how many days there are. Read a longer table, or type a rate.

Part of the traffic: `enrolled=` is the share of users enrolled, from day 1, or a share for each day from a day on. `holds=` says that the table holds only a part of the traffic.

```python
import increment as incr

ramp = incr.Traffic.weekly(7_000, enrolled={1: 0.05, 8: 0.5})  # 5% for a week, half from day 8
incr.sample_size(incr.Baseline.mean(20, 20), lift=0.05, traffic=ramp)
```
```text
Plan(n_total=13190, n_control=6595, n_treatment=6595, lift=0.05 (+5%), power=0.8, alpha=0.05,
     alternative='two-sided', days=35, entry_days=35)
```

With looks, `days_expected` is the number of days the experiment takes on average, and `days` the most it takes.
