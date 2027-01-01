# Planning: how many users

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

`icc` says how alike the users of one store are; what counts is the number of stores, more than of users. With few stores in the pilot the answer is rough. It more often asks for too many than for too few, because the spread is raised for what a small pilot cannot know. A plan from fewer than 30 stores carries the note `small_pilot`, and `plan.notes` says how far off it can be.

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
