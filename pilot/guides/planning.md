# Planning: how many users

A baseline says what the metric looks like today. Read it from past users, or type it.

| You know | Baseline |
|---|---|
| past users | `incr.Baseline.from_data(df, incr.mean("revenue", covariate="pre_revenue"))` |
| a rate | `incr.Baseline.conversion(0.10)` |
| an average and its spread | `incr.Baseline.mean(20, 20)` |
| two averages, for a ratio | `incr.Baseline.ratio(16.2, 1.2, 17, 1.1, 0.6)`: the averages, their spreads, their correlation |

```python
incr.sample_size(incr.Baseline.from_data(df, incr.mean("revenue")), lift=0.03)
incr.sample_size(incr.Baseline.from_data(df, incr.mean("revenue", covariate="pre_revenue")), lift=0.03)
incr.sample_size(incr.Baseline.mean(20, 20), diff=1.0, allocation={"control": 0.8, "treatment": 0.2}, power=0.9)
```
```text
Plan(n_control=18037, n_treatment=18037, n_total=36074, lift=0.03 (+3%), power=0.8, alpha=0.05, alternative='two-sided')
Plan(n_control=13499, n_treatment=13499, n_total=26998, lift=0.03 (+3%), power=0.8, alpha=0.05, alternative='two-sided')
Plan(n_control=20432, n_treatment=5108, n_total=25540, lift=0.05 (+5%), power=0.9, alpha=0.05, alternative='two-sided')
```

`n_total` counts every arm. `sample_size` takes `lift=`, or `diff=` in the metric's units; `power` takes that and `n_control=`, `mde` takes `n_control=` alone. A baseline from data allows a little for the pilot's own size.

**The metric in its plan.** With a spec, the size is for the test the metric will get there:

```python
half = incr.Randomized(allocation={"control": 0.5, "treatment": 0.5})
spec = incr.Spec(control="control", arm="variant", design=half, metrics=[
    incr.mean("revenue", role="primary", better="higher"),
    incr.conversion("purchased", role="primary", better="higher"),
    incr.conversion("refunded", role="guardrail", better="lower", margin_lift=0.30),
])
incr.sample_size(incr.Baseline.from_data(df, incr.mean("revenue")), spec, metric="revenue", lift=0.03)   # shares alpha
incr.sample_size(incr.Baseline.conversion(0.031), spec, metric="refunded", lift=0.0)   # to show it is no worse
```
```text
Plan(n_control=21842, n_treatment=21842, n_total=43684, lift=0.03 (+3%), power=0.8, alpha=0.025, alternative='two-sided')
Plan(n_control=7959, n_treatment=7959, n_total=15918, lift=0.0 (0%), power=0.8, alpha=0.05, alternative='less')
```

**Whole stores.** When stores are assigned, name the arms and the cluster, so that the pilot shows how much stores differ:

```python
store = pl.col("user_id") % 40
stores = df.with_columns(
    store=store, variant=pl.when(store < 20).then(pl.lit("control")).otherwise(pl.lit("treatment")),
    revenue=pl.col("revenue") + (store * 7 % 20) * 0.4,             # some stores sell more than others
)
by_store = incr.Randomized(cluster="store")
pilot = incr.Baseline.from_data(stores, incr.mean("revenue"), arm="variant", control="control", design=by_store)
pilot
incr.sample_size(pilot, lift=0.05)
```
```text
Baseline(mean=20.5639, sd=20.2205 (17.1801 measured), cluster_size=500, icc=0.0195124, pilot_clusters=20)
Plan(n_control=66238, n_treatment=66238, n_total=132476, lift=0.05 (+5%), power=0.8, alpha=0.05, alternative='two-sided', clusters_control=133, clusters_treatment=133, notes=['small_pilot'])
```

`icc` says how alike the users of one store are; what counts is the number of stores, more than of users. With few stores in the pilot the answer is rough. It more often asks for too many than for too few, because the spread is raised for what a small pilot cannot know. A plan from fewer than 30 stores carries the note `small_pilot`, and `plan.notes` says how far off it can be.

A guardrail with `margin_diff=` cannot be sized yet. The analysis tests it at any size; only the planning is missing. Do not size it as the `margin_lift=` that equals it: that is another test, and for refunds of 3.1% with one point to spare it asks for nearly twice the users needed.

**A monitored experiment.** With looks in the spec you get two sizes: the most you may need, and what you will need on average because you may stop early.

```python
monitored = spec.replace(
    unit="user_id", exposed="enrolled_on", metrics=[incr.mean("revenue", role="primary", better="higher")],
    sequential=incr.Sequential(method="asymptotic", looks=14),
)
sized = incr.sample_size(incr.Baseline.from_data(df, incr.mean("revenue")), monitored, metric="revenue", lift=0.03)
sized
monitored = monitored.replace(sequential=sized.sequential)      # tuned to that size: declare this one
```
```text
Plan(n_control=31710, n_treatment=31710, n_total=63420 at most, n_expected=41863 on average, lift=0.03 (+3%), power=0.8, alpha=0.05, alternative='two-sided', sequential=incr.Sequential(method='asymptotic', expected_units=63420, looks=14))
```

Without looks the same question took 36,074 users: monitoring costs three quarters more at worst, and a sixth on average. That average holds if the lift is the one you asked about; without any lift you run almost to the end. In simulated experiments, plans for 80% power had 79 to 83%.

`method="exact"` costs far more users. For +10% on a 10% rate:

| | At most | On average |
|---|---|---|
| one test at the end | 31,194 | 31,194 |
| looks, `"asymptotic"` | 51,884 | 34,249 |
| looks, `"exact"`, `baseline_rate=0.1` | 118,926 | 85,356 |
| looks, `"exact"` | 144,082 | 107,489 |

| What else it depends on | On a typed baseline |
|---|---|
| a covariate | `rho=`, its correlation with the metric |
| whole clusters | `cluster_size=`, `icc=`, `cluster_size_cv=` |
| only some users can react | `eligible=`, their share |
| only some take it up | `uptake=`, the share moved by the encouragement |
| a category taken out | `absorbed=`, the share of the variance between its levels |

`set_by='error'` in a plan means that the size is set by how well control's average must be known for a lift to be shown at all, not by the power.

Percentiles are planned from data only. Two segments: [segments](segments.md). Stores that take turns: [switchbacks](switchbacks.md).
