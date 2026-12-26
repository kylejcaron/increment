# incr

You ran an experiment. `incr` tells you what changed, how sure you can be, and whether what you set out to show has been shown.

You give it a table (polars, pandas or pyarrow) and say which columns matter. You get back a small table to read.

1. [Did it work?](#1-did-it-work)
2. [Can I get a sharper answer?](#2-can-i-get-a-sharper-answer)
3. [Does it work the same everywhere?](#3-does-it-work-the-same-everywhere)
4. [Can we ship it?](#4-can-we-ship-it)
5. [May I look before it ends?](#5-may-i-look-before-it-ends)
6. [How many users do I need?](#6-how-many-users-do-i-need)
7. [What if the events are in a warehouse?](#7-what-if-the-events-are-in-a-warehouse)
8. [What if stores switch back and forth?](#8-what-if-stores-switch-back-and-forth)
9. [How do I read, keep and share a result?](#9-how-do-i-read-keep-and-share-a-result)
10. [What if I ask for something wrong?](#10-what-if-i-ask-for-something-wrong)

Then: [everything else it does](#everything-else-it-does), [the options](#the-options), [what combines](#what-combines), [the words in a result](#the-words-in-a-result), and [from today's calls](#from-todays-calls).

Outputs are what a Python prompt shows. Shares, rates and margins are fractions: `0.05` is 5%.

<details>
<summary>The example table, <code>df</code>: 20,000 users, one row each. Run this first to follow along.</summary>

```python
from datetime import timedelta
import numpy as np
import polars as pl
import incr

rng = np.random.default_rng(7)
n = 20_000
treated = rng.random(n) < 0.5
pre_revenue = rng.gamma(2, 15, n)                      # last month's spend, which predicts this month's
orders = rng.poisson(1.2 + 0.05 * treated)
spend = 5 + 0.6 * pre_revenue + treated + rng.normal(0, 10, n)
df = pl.DataFrame({
    "user_id": np.arange(n),
    "variant": np.where(treated, "treatment", "control"),
    "country": rng.choice(["us", "eu", "apac"], n, p=[0.5, 0.3, 0.2]),
    "enrolled_on": np.datetime64("2025-03-01") + np.arange(n) // 1000,
    "revenue": np.where(orders > 0, spend, 0).clip(0),
    "orders": orders,
    "purchased": orders > 0,
    "refunded": rng.random(n) < 0.031,
    "pre_revenue": pre_revenue,
})
```

</details>

## 1. Did it work?

```python
incr.analyze(df, arm="variant", control="control", unit="user_id", metrics=[   # without unit=, repeated users are not noticed
    incr.mean("revenue"),              # average per user
    incr.ratio("revenue", "orders"),   # total revenue over total orders
    incr.conversion("purchased"),      # share of users
])
```
```text
metric          arm        control  treatment  effect  effect_lower  effect_upper  scale  confidence  p_value   finding       reason
revenue         treatment  16.2405  17.1514    0.0561  0.0268        0.0862        lift   0.95        0.000139  higher        null
revenue/orders  treatment  13.5079  13.6649    0.0116  -0.0161       0.0402        lift   0.95        0.416     inconclusive  null
purchased       treatment  0.6992   0.7142     0.0214  0.0033        0.0398        lift   0.95        0.0201    higher        null
```

One row per metric. A `lift` is relative to control: revenue rose 5.6%, and any lift from 2.7% to 8.6% fits the data. `finding` is the conclusion in one word; `inconclusive` means not settled, not "no effect". Below about 2,100 conversions per arm a conversion is tested exactly, so its `p_value` is larger than the textbook one, which is that of `incr.mean("purchased")`.

## 2. Can I get a sharper answer?

If you know something about each user from before the experiment, name it as the `covariate` (this is CUPED).

```python
incr.analyze(df, arm="variant", control="control", metrics=[
    incr.mean("revenue"),
    incr.mean("revenue", covariate="pre_revenue", name="revenue_adjusted"),
])
```
```text
metric            arm        control  treatment  effect  effect_lower  effect_upper  scale  confidence  p_value   finding  reason
revenue           treatment  16.2405  17.1514    0.0561  0.0268        0.0862        lift   0.95        0.000139  higher   null
revenue_adjusted  treatment  16.2405  17.1514    0.0648  0.0392        0.0910        lift   0.95        4.11e-07  higher   null
```

The arm averages stay; the interval of the effect is 13% narrower, from the same users. Choose beforehand which of the two rows you will act on. A category such as `country`, or a list of columns, works too: [covariates](guides/covariates.md).

## 3. Does it work the same everywhere?

```python
by_country = incr.analyze(df, arm="variant", control="control", by="country", metrics=[
    incr.mean("revenue", better="higher"),       # with a good side, a finding reads better or worse
])
by_country
incr.heterogeneity.contrast(by_country, "apac", "us")
```
```text
metric   segment  arm        control  effect  effect_lower  effect_upper  scale  confidence  p_value  finding  reason
revenue  apac     treatment  16.1243  0.0711  0.0067        0.1397        lift   0.95        0.03     better   null
revenue  eu       treatment  16.0687  0.0544  0.0009        0.1107        lift   0.95        0.0464   better   null
revenue  us       treatment  16.3869  0.0513  0.0105        0.0936        lift   0.95        0.0132   better   null
revenue, treatment: the effect in apac is not shown to differ from that in us, lift 0.0189 (-0.0534 to 0.0966, confidence 0.95)
```

Each row is a segment on its own. They are selected together, so that about 10% of the ones reported as changed are false alarms, [more with skewed values in unequal arms](guides/segments.md). That `apac` shows the larger lift does not show that it *is* larger: ask for the difference, as in the last line, or for all segments at once with [`incr.heterogeneity.test`](guides/segments.md).

## 4. Can we ship it?

Say beforehand what has to be true: revenue goes up, and refunds do not rise by more than one percentage point.

```python
half = incr.Randomized(allocation={"control": 0.5, "treatment": 0.5})
spec = incr.Spec(
    arm="variant", control="control", unit="user_id", design=half,
    metrics=[
        incr.mean("revenue", role="primary", better="higher"),
        incr.conversion("refunded", role="guardrail", better="lower", margin_diff=0.01),
        incr.conversion("purchased", role="secondary", better="higher"),
    ],
)
result = incr.analyze(df, spec)
result
```
```text
metric     arm        control  treatment  effect   effect_lower  effect_upper  scale  confidence  p_value   finding   reason
revenue    treatment  16.2405  17.1514    0.0561   0.0268        0.0862        lift   0.95        0.000139  better    null
refunded   treatment  0.0317   0.0309     -0.0009  -0.0049       0.0032        diff   0.9         6.59e-06  no_worse  null
purchased  treatment  0.6992   0.7142     0.0214   0.0033        0.0398        lift   0.95        0.0236    better    null
decision: pass
arm sizes: consistent with each unit drawn on its own at these shares
```

`pass` means that every primary is `better`, every guardrail is `no_worse` than its margin, and the arm sizes fit the plan; otherwise the verdict is `block` or `not_evaluated`, with its reasons and the metrics they are about. A guardrail whose whole interval lies beyond its margin is `worse`. With several treatment arms every arm has to pass; `result.decision.arms["green"]` is the verdict of one, and picking the arm that passes is honest, as the primaries share `alpha` over the arms. Secondaries inform and never decide. A `Spec` holds the keywords of `analyze` as one value.

## 5. May I look before it ends?

Stopping an ordinary result when it looks good gives far more false alarms than 5%. Declare the looks, and you may stop at any of them.

```python
plan = spec.replace(
    exposed="enrolled_on",
    metrics=[incr.mean("revenue", role="primary", better="higher")],
    sequential=incr.Sequential(method="asymptotic", expected_units=20_000),
)
ten_days = df.filter(pl.col("enrolled_on") <= pl.date(2025, 3, 10))    # complete days only
look = incr.analyze(ten_days, plan)
look
look.save("checkout-2025-03-10.look")
look = incr.analyze(df, previous=incr.load("checkout-2025-03-10.look"))   # any later look: the plan comes with it
```
```text
metric   arm        effect  effect_lower  effect_upper  scale  confidence  finding  reason
revenue  treatment  0.0765  0.0112        0.1462        lift   0.95        better   null
decision: pass
arm sizes: consistent with each unit drawn on its own at these shares
```

The interval is wider than an ordinary one. Pass every user so far, once their outcomes no longer change; `previous=` checks that the earlier ones are as they were. `"asymptotic"` starts at 20 users per arm, and waits longer for [skewed data in unequal arms](guides/looks.md); for conversions `method="exact"` holds at every look, at the price of more users. Keep a file for each look: when an order is corrected, [you go back to the one before](guides/looks.md).

## 6. How many users do I need?

```python
revenue = incr.Baseline.from_data(df, incr.mean("revenue"))   # users like those you will enroll
incr.sample_size(revenue, lift=0.03)                          # to detect +3%, 80% of the time
incr.mde(revenue, n_control=10_000)                           # the smallest lift 10,000 per arm detects
incr.power(incr.Baseline.conversion(0.10), lift=0.10, n_control=10_000)   # a 10% rate, from memory
```
```text
Plan(n_control=18570, n_treatment=18570, n_total=37140, lift=0.03 (+3%), power=0.8, alpha=0.05, alternative='two-sided', pilot_units=20000)
Plan(n_control=10000, n_treatment=10000, n_total=20000, lift=0.0411 (+4.11%), power=0.8, alpha=0.05, alternative='two-sided', pilot_units=20000)
Plan(n_control=10000, n_treatment=10000, n_total=20000, lift=0.1 (+10%), power=0.5981, alpha=0.05, alternative='two-sided')
```

`n_total` counts all arms. Pass a `spec` and `metric=` to size a metric for the test it will get there: its share of `alpha`, its margin, its looks. [Planning](guides/planning.md) has clusters, segments, percentiles and monitored experiments.

## 7. What if the events are in a warehouse?

Say who was exposed, and what to measure on them afterwards. The tables are [Ibis](https://ibis-project.org) tables; one query is sent, and only totals come back.

<details>
<summary>The same users as two warehouse tables, in DuckDB</summary>

```python
import ibis

con = ibis.duckdb.connect()
day = pl.col("enrolled_on").cast(pl.Datetime) + timedelta(hours=9)
_ = con.create_table("exposures", df.select("user_id", "variant", "country", exposed_at=day))
before = df.select("user_id", amount="pre_revenue", purchased_at=day - timedelta(days=5))
after = df.filter(pl.col("purchased")).select(
    "user_id", amount=pl.col("revenue") / pl.col("orders"), purchased_at=day + timedelta(days=3),
    copies=pl.int_ranges(0, "orders"),
).explode("copies").drop("copies")
visitor = before.head(1).with_columns(user_id=-pl.col("user_id") - 1, purchased_at=pl.datetime(2025, 4, 2))
_ = con.create_table("purchases", pl.concat([before, after, visitor]))
```

</details>

```python
purchases = incr.measure.Events(con.table("purchases"), time="purchased_at")
exposures = incr.Exposures(
    con.table("exposures"), unit="user_id", arm="variant", exposed="exposed_at",
    start="2025-03-01", end="2025-03-20", observed_through="2025-04-02",
    measures={
        "revenue": incr.measure.total(purchases, "amount", days=14),
        "orders": incr.measure.count(purchases, days=14),
        "purchased": incr.measure.occurred(purchases, days=14),
        "pre_revenue": incr.measure.total(purchases, "amount", pre_days=14),
    },
)
incr.analyze(exposures, control="control", metrics=[
    incr.mean("revenue", covariate="pre_revenue"), incr.ratio("revenue", "orders"), incr.conversion("purchased"),
])
```
```text
metric          arm        control  treatment  effect  effect_lower  effect_upper  scale  confidence  p_value   finding       reason
revenue         treatment  16.2405  17.1514    0.0648  0.0392        0.0910        lift   0.95        4.11e-07  higher        null
revenue/orders  treatment  13.5079  13.6649    0.0116  -0.0161       0.0402        lift   0.95        0.416     inconclusive  null
purchased       treatment  0.6992   0.7142     0.0214  0.0033        0.0398        lift   0.95        0.0201    higher        null
```

The numbers are those of journeys 1 and 2. `days=14` is the day of exposure and the 13 after it; a user whose 14 days are not over by `observed_through`, the last day your events are complete, is left out and counted. [Warehouse](guides/warehouse.md) has the other measures, definitions kept in YAML, and results by day.

## 8. What if stores switch back and forth?

When users of one store affect each other, the store takes turns: treated for a while, then not. Draw the schedule before you start, run it, and pass it as the design.

```python
law = incr.switchback.Paired(shared=False, washout=1, observe=3)   # hours: drop 1 after each switch, keep 3
stores = [f"store-{k}" for k in range(1, 13)]
schedule = incr.switchback.draw(law, units=stores, cycles=20, seed=7, control="control", unit="store")
schedule.to_frame().head(2)                                        # hand this to whoever switches
```
```text
shape: (2, 4)
┌─────────┬───────┬────────┬───────────┐
│ store   ┆ cycle ┆ period ┆ arm       │
│ ---     ┆ ---   ┆ ---    ┆ ---       │
│ str     ┆ i64   ┆ i64    ┆ str       │
╞═════════╪═══════╪════════╪═══════════╡
│ store-1 ┆ 0     ┆ 0      ┆ control   │
│ store-1 ┆ 0     ┆ 1      ┆ treatment │
└─────────┴───────┴────────┴───────────┘
```

<details>
<summary>What the stores then measured: <code>hours</code>, one row per store and hour</summary>

```python
hours = schedule.to_frame().join(pl.DataFrame({"step": range(4)}), how="cross")
usual = 30 + hours["store"].str.slice(6).cast(int)
hours = hours.with_columns(orders=rng.poisson(usual + 1.5 * (hours["arm"] == "treatment")))
```

</details>

```python
incr.analyze(hours, design=schedule, metrics=[incr.mean("orders", better="higher")])
```
```text
metric  arm        control   effect  effect_lower  effect_upper  scale  confidence  p_value  finding  reason
orders  treatment  110.6333  2.9792  0.8099        5.1485        diff   0.95        0.0116   better   null
note: tests are t approximations on 12 independent units: so few that intervals can be too narrow and false alarms too frequent
```

The effect is a difference: about three more orders per kept window of three hours. [Switchbacks](guides/switchbacks.md) has other schedules, timestamps, and how many stores you need.

## 9. How do I read, keep and share a result?

```python
row = result.row(metric="revenue")
row.lift, row.lift_lower, row.lift_upper               # also row.diff, row.p_value, row.n_treatment, ...
result.decision
incr.explain("no_worse")                               # any finding, reason, note or refusal code
```
```text
(0.05608468695155234, 0.026849247394580562, 0.08615248912480689)
Decision(verdict='pass', reasons=(), metrics={}, arms={'treatment': Verdict(verdict='pass', reasons=(), metrics={})})
"Any loss is shown to stay within the metric's margin, which proves no gain."
```
```python
frame = result.to_frame()                              # at most 12 columns; detail="full" has them all
result.save("checkout.result")                         # incr.load("checkout.result") gives it back, with its spec
incr.dashboard.html(df, spec, path="checkout.html")    # one page to send around; .show(df, spec) in a notebook
```

For a slide, copy the page's Results table, which says `+5.6%` and not `0.0561`; every table there is also a CSV.

To keep every run of an experiment, with what was decided and by whom, use a [store](guides/store.md).

## 10. What if I ask for something wrong?

You get a refusal before any number is computed, and it says what to write.

```python
incr.analyze(df, arm="variant", control="ctrl", metrics=[incr.mean("revenue")])
```
```text
InvalidArgument: control='ctrl': the control is not one of the arms
  allowed: 'control', 'treatment'
  try:     control=<one of 'control', 'treatment'>
  code:    unknown_control
```
```python
incr.quantile("latency_ms", 0.9, role="guardrail", better="lower", margin_diff=20)
```
```text
Unsupported: margin_diff=20: a quantile has no test against a margin; count the units over a limit instead
  allowed: 'column', 'q', 'name', 'role', 'better', 'missing', 'prior'
  try:     incr.conversion('<a 0/1 column: latency_ms over your limit>', role='guardrail', better='lower', margin_diff=<a loss>) or without role= and margin_diff=
  code:    unsupported
```

Every refusal is an `incr.IncrError` with `code`, `field`, `value`, `allowed`, `reason` and `route`. Thin data is no refusal: that row has no numbers, its `reason` says why, and the other rows stand.

## Everything else it does

| Your question | You write | More |
|---|---|---|
| **About a metric** | | |
| Did the slow requests get faster? | `incr.quantile("latency_ms", 0.9)` | [percentiles](guides/percentiles.md) |
| Did people come back in week two? | `incr.retention("active", band=(7, 14))` | [days](guides/days.md) |
| Do a few huge orders drown the rest? | `incr.mean("revenue", cap=500)`, a cap fixed beforehand | [caps](guides/caps.md) |
| What does an empty value mean? | `missing="zero"` or `missing="skip"` on the metric; without it, a gap refuses the call | [options](#the-options) |
| Can I use several covariates, a category, a model's prediction? | `incr.mean("revenue", covariate=["pre_revenue", "country"])` | [covariates](guides/covariates.md) |
| How likely is it that treatment is better? | `incr.mean("revenue", better="higher", prior=incr.bayes.Normal(0, 0.05))` | [priors](guides/priors.md) |
| Can I use my own statistic? | `incr.custom("orders", my_function)` | [your own statistic](guides/custom.md) |
| **About the experiment** | | |
| Whole stores were assigned, not users | `design=incr.Randomized(cluster="store_id")` | [small samples](guides/small-samples.md) |
| Only users who saw the page can react | `incr.Exposures(..., trigger=incr.measure.occurred(views))` | [warehouse](guides/warehouse.md) |
| We could only encourage people | `design=incr.Encouragement(uptake="clicked", exclusion="...")` | [encouragement](guides/encouragement.md) |
| People chose for themselves | `design=incr.Observational(adjust=["tenure_days", "plan"])` | [not randomized](guides/not-randomized.md) |
| How does it develop day by day? | `trend="cumulative"` | [days](guides/days.md) |
| Is the data in order? | `incr.health.check(df, spec)` | [data checks](guides/health.md) |
| **Beyond one result** | | |
| Does the effect differ, and where does it pay? | `incr.heterogeneity.test(by_country)`, `incr.heterogeneity.rollout(by_country, cost_diff=0.60)` | [segments](guides/segments.md) |
| Whom should we treat? | `incr.targeting.rule(df, spec, metric="revenue", vary_by=["pre_revenue"], fraction=0.4)` | [targeting](guides/targeting.md) |
| What is it worth for the whole site? | `incr.sitewide.impact(result, metric="revenue", site_total=5_000_000)` | [sitewide](guides/sitewide.md) |
| Do two experiments disturb each other? | `incr.overlap.analyze(df, arms=["checkout", "banner"], controls=["off", "off"], metrics=[...])` | [overlap](guides/overlap.md) |
| Would another policy have earned more? | `incr.logged_policy.compare(trace, target=new, reference=old)` | [logged policies](guides/logged-policies.md) |
| Which arm does this user get? | `incr.assignment.compile(config).assign("checkout", "user-42")` | [assignment](guides/assignment.md) |
| Where should a bandit send traffic? | `incr.assignment.bandit_weights(arms, minimize="cost")` | [assignment](guides/assignment.md) |
| I only have averages, not users | `incr.Summary.from_stats(stats, metrics=[incr.mean("revenue")])`, then `analyze` it | [summaries](guides/summaries.md) |

## The options

A unit is what was assigned to an arm: a user, a device, a store. Column names are text. "Required" says when leaving an option out is refused.

**`incr.analyze(data, spec=None, *, ...)`.** `data` is a dataframe or an Ibis table with one row per user (or per user and day), an `incr.Exposures`, or a summary. The other keywords are also those of `incr.Spec(...)`; a keyword the spec already sets is refused.

| Keyword | Values | Default | Required |
|---|---|---|---|
| `metrics` | a list of metrics with different names | | always |
| `arm`, `control` | the column of arms; the arm the others are compared with, which can be any arm | | always, unless `data` or `design` names them |
| `unit` | the column of user ids | every row is one unit | with `date=` or `sequential=` |
| `by` | one column to split by, known before the experiment | no split | |
| `design` | `incr.Randomized(...)`, a switchback schedule, `incr.Encouragement(...)`, `incr.Observational(...)` | `incr.Randomized()` | |
| `alpha` | the chance of a false alarm, shared by the primaries and arms | `0.05` | |
| `alternative` | `"two-sided"`; `"greater"` or `"less"` looks for a change in that direction only, in every metric without a margin | `"two-sided"` | |
| `fdr` | the share of false alarms allowed among selected secondaries | `0.10` | |
| `segment_correction`, `segment_fdr` | how segments are selected: `"fdr"`, `"bonferroni"`, `"none"`; the share for `"fdr"` | `"fdr"`, `0.10`; with `trend=` or an encouragement `"none"`; with `"asymptotic"` looks `"bonferroni"` | |
| `exposed` | the column of when a unit entered | | with `sequential=`, `trend=`, `days=`, `incr.retention` |
| `date` | the column of each row's day, when rows are per user and day. A user without any row [is not counted](guides/days.md) | | with `trend=`, `days=`, `incr.retention` |
| `trend` | `"cumulative"`, `"daily"` or `"completed"`: a row per day, to watch | one row | |
| `sequential` | `incr.Sequential(...)`: a plan of several looks | one look | |
| `previous`, `freeze` | the look before; metrics that keep to its units from now on. Only for `analyze` | | `previous` from the second look on |

**A metric:** `incr.mean(column)`, `incr.ratio(numerator, denominator)`, `incr.conversion(column)` for true/false or 0/1, `incr.retention(column, band)`, `incr.quantile(column, q)`, `incr.custom(column, fn)`.

| Keyword | Values | Default |
|---|---|---|
| `name` | what its row is called | the column, or `numerator/denominator` |
| `role` | `"primary"` and `"guardrail"` decide, `"secondary"` informs | reported as it is, and decides nothing |
| `better` | `"higher"` or `"lower"`; required for a guardrail, and for a primary to `pass` | findings read `higher` or `lower` |
| `margin_lift`, `margin_diff` | the loss you accept, as a fraction of control or in the metric's units. A guardrail needs one of them; any other metric with one is tested for being no worse, too, instead of for a change | |
| `covariate` | a column known before the experiment, or a list | |
| `missing` | an empty value `"refuse"`s the call, counts as `"zero"`, or the unit is left out: `"skip"`, and a note counts them | `"refuse"` |
| `covariate_missing` | an empty covariate `"refuse"`s the call, or is filled: `"zero"`, `"mean"`, `"indicator"` ([which one](guides/covariates.md)) | `"refuse"` |
| `cap`, `floor` | limits on a unit's value, for a mean | |
| `days` | count only so many days, the day of exposure first. In a warehouse the measure has this option | every day |
| `method` | `"exact"`: a conversion is always tested exactly | exact below about 2,100 conversions per arm |
| `prior` | `incr.bayes.Normal(mean, sd)`, `incr.bayes.StudentT(df, scale)`, `incr.bayes.Mixture(weights, means, sds)` | |
| `takes` | for `incr.custom`: `"arms"`, or `"units"` for a function that needs everyone at once | `"arms"` |

**`incr.Randomized(...)` and `incr.Sequential(...)`**

| Keyword | Values | Default |
|---|---|---|
| `allocation` | arm to planned share, control included | not declared, so arm sizes are not checked and nothing can `pass` |
| `scheme` | how units were drawn, written only when it was not each on its own: `"blocked"`, `"fixed_counts"`, `"quota"` or `"adaptive"`, whose arm sizes no test here can check | `"independent"`: each unit drawn on its own, at shares that did not change |
| `cluster` | the column of the groups that were assigned as a whole | units were assigned |
| `method` | `"exact"` for conversions; `"asymptotic"` for means, ratios and conversions, with one treatment arm | required |
| `expected_units` | about how many users you expect in all, all arms: where the interval is narrowest. `incr.sample_size(...)` finds it | required to analyze with `"asymptotic"` |
| `baseline_rate` | the control rate you expect; it changes power, not validity | for `"exact"` |
| `segments` | the values of the `by=` column, fixed before the first look: `{"country": ["us", "eu"]}` | |
| `looks` | how many looks you plan; read only when sizing | `14` |

## What combines

"no" is refused before any data is read, with the way around it.

| | mean | ratio | conversion | retention | quantile | custom |
|---|---|---|---|---|---|---|
| `covariate=` | yes | yes | yes | yes | no | no |
| `role="primary"` or `"secondary"` | yes | yes | yes | yes | yes | no |
| `role="guardrail"` | yes | yes | yes | yes | no | no |
| `alternative="greater"` | yes | yes | yes | yes | no | yes |
| `cap=` | yes | no | no | no | no | no |
| `days=` | yes | yes | yes | no | no | yes |
| `prior=` | yes | yes | yes | yes | yes | no |
| `by=` | yes | yes | yes | yes | no | yes |
| `trend=` | yes | yes | yes | yes | no | yes |
| `Randomized(cluster=)` | yes | yes | yes | yes | no | no |
| `Sequential(method="exact")` | no | no | yes | yes | no | no |
| `Sequential(method="asymptotic")` | yes | yes | yes | yes | no | no |
| `Encouragement(...)` | yes | no | yes | no | no | no |
| `Observational(...)` | yes | no | yes | yes | no | no |
| a switchback schedule | yes | yes | yes | no | no | no |

Some options exclude each other: `method="exact"` takes no covariate, prior or cluster; whole clusters take no covariate, `days=` or `trend=`, and retention only from a warehouse; `trend=` takes no cap, and a covariate only from a warehouse.

## The words in a result

| Word | Means |
|---|---|
| `control`, `treatment` | each arm's plain average, ratio or rate; where people chose for themselves, the averages after adjustment, with the plain ones as `unadjusted_control` and `unadjusted_treatment` in full detail |
| `effect`, `scale` | the estimate, with `effect_lower` and `effect_upper`; `lift` is treatment over control minus one, `diff` is treatment minus control |
| `confidence` | how often an interval made this way covers the truth. A guardrail and a one-sided test show 0.9 at `alpha=0.05`: 5% on the one side that counts |
| `finding` | `better`, `worse`, which with a margin means beyond it; `higher`, `lower` when the metric does not say which way is good; `no_worse`; `inconclusive`; `unavailable`; `monitoring` for a row of one day; `reported` for your own statistic |
| `reason` | why a number on the row is missing |
| `decision` | `pass`, `block` or `not_evaluated`, with its `reasons`, the `metrics` of each, and the same for each treatment arm in `arms`. A call with `by=` or `trend=` never decides |
| arm sizes | whether the arms have the shares planned: `consistent`, `mismatch` or `unavailable`. The check may be repeated daily and raises a false alarm once in 1,000 experiments |
| `estimand` | whose effect, under an encouragement: `itt` of being encouraged, `late` of taking it up; `unadjusted` where people chose their arm and nothing is adjusted for |

`incr.explain(code)` gives a sentence for every finding, reason, note and refusal, and what to do about it.

Six rules hold everywhere:

1. A question is a lowercase call on your data; what you declare and what you get back are capitalized: `incr.analyze`, `incr.Spec`, `incr.Result`.
2. An option sits on the thing it is about: on the metric, on the design, or on the call.
3. A fact is said once. What the data, the design, the spec or the look before already says is not said again.
4. `lift` is always relative and `diff` always in the metric's units, also in `margin_lift`, `margin_diff` and in sizing.
5. A keyword left out has the default above. None of them depends on what the data show, except the test of a conversion.
6. A row without a number has a `reason`. A call that makes no sense is refused, with what to write.

## From today's calls

Answers that change on purpose are listed in [DIFFERENCES.md](DIFFERENCES.md). "Not carried" has no counterpart; what to do instead follows it.

**`increment`**

| Today | New |
|---|---|
| `from_frame(df, shape="summary", unit=, group=, control=, metrics=, plan=)` then `run(experiment, reader)`; `Experiment`, `ExperimentReader`, `SourceReference` | `incr.analyze(df, arm=, control=, unit=, metrics=)`, one call; the keywords as a value: `incr.Spec` |
| `shape="panel"`, `exposure_date=`; `View.daily()`, `View.asof()`, `View.breakout(...)` | `date=`, `exposed=`; `trend="daily"`, `trend="cumulative"`, `by=`, one per call |
| `from_definitions`, `load_definitions`, `Definitions`, `ExperimentDefinition` | `incr.warehouse.load(path, con)`, or `incr.Exposures` in Python |
| `from_unit_day_artifact` | `exposures.units(spec)` written where you like, or `summary.save(path)` |
| `from_moments` | `incr.Summary.from_stats(stats, metrics=)`, or `incr.load(path)` of a saved summary |
| `from_switchback_frame`, `draw_switchback_schedule`, `SwitchbackObservationSchedule` | `design=schedule` in `analyze`; `incr.switchback.draw`; `incr.switchback.Schedule(law, log, units=, cycles=, control=)` |
| `Metric`, `MetricSpec(type="mean", value_column=)` | `incr.mean(column)` and its siblings: the kind is the function |
| `Method`, `MethodSpec`, `CupedCovariate`, `CupedCovariateBinding`; `sensitivity_methods` | `covariate=`, `covariate_missing=`; a second metric with its own `name=` |
| `Winsorization(upper_value=, lower_value=)` | `cap=`, `floor=`. By percentile: not carried; take the number from earlier data |
| `AnalysisPlan`, `ExperimentMetric(margin=, margin_abs=)`, `MultiplicitySpec` | `role=`, `margin_lift=`, `margin_diff=` on the metric; `fdr=`, `segment_correction=`, `segment_fdr=` in the call |
| `Design`, `Randomized(control_group=, allocation_scheme=)` | `control=` in the call; `incr.Randomized(allocation=, scheme=, cluster=)` |
| `Encouragement`, `UptakeSpec`, `ExclusionRestriction` | `incr.Encouragement(uptake=, uptake_days=, exclusion="<why>")` |
| `Observational`, `AdjustmentSet`, `IdentificationGate` | `incr.Observational(adjust=, method=, min_overlap=, max_imbalance=)` |
| `InferenceSpec(kind="always_valid")`, `"asymptotic_mean"` | `incr.Sequential(method="exact")`, `"asymptotic"` |
| `RunResult`, `render` | `incr.Result`, `print(result)` |
| `Runnable`, `runnable` | `incr.Spec(...)` refuses what cannot run, before there is data |
| `EvidenceProvider` | not carried; reduce your source to `incr.Summary.from_stats` |
| `__version__` | `incr.__version__`; `result.provenance["release"]` says which release made a result |
| `UnverifiedWarehouseWarning` | not carried |

**`increment.estimators`, `increment.power`**

| Today | New |
|---|---|
| `Baseline(mean=, var=)`, `Baseline.from_proportion`, `SummaryStats` | `incr.Baseline.mean(mean, sd)`, `incr.Baseline.conversion(rate)`, `incr.Baseline.from_data` |
| `required_sample_size`, `achieved_power`, `minimum_detectable_effect`; `PowerDesign`, `ArmPlanningProcedure`, `AnalysisAxes`, `FamilyPolicy`, `MetricCapabilities`, `PlanningFamilyExpansion`, `RelativeDecisionPolicy`, `FixedInference`, `Assignment`, `ParallelAssignment` | `incr.sample_size`, `incr.power`, `incr.mde`, with a `spec` and `metric=` for the test |
| `power_curve`, `PowerCurve`, `PowerCurvePoint`; `PowerResult` | a loop over `incr.power`; `incr.Plan` |
| `segment_pairwise_required_sample_size`, `segment_pairwise_achieved_power`, `segment_pairwise_minimum_detectable_effect`; `joint_q_power_fixed`, `joint_q_power_random` | the same three solvers on `incr.heterogeneity.Pair`; `incr.heterogeneity.test_power` |
| `switchback_required_blocks_or_units`, `switchback_achieved_power`, `switchback_minimum_detectable_effect`, `switchback_profile_plan`; `SwitchbackBaseline`, `SwitchbackWindowBaseline`, `SwitchbackTrajectoryBaseline`, `SwitchbackConversionBaseline`; `SwitchbackPowerResult`, `SwitchbackWindowPowerResult`, `SwitchbackProfilePlan`, `ContrastDecisionProcedure`, `ProspectiveAssumptionProvenance` | the same three solvers on a baseline of `incr.switchback.Baseline` or `incr.Baseline.from_data(pilot, metric, design=schedule)`; `incr.switchback.Plan` |
| `switchback_schedule_refusal_probability` | `incr.switchback.unusable_chance` |
| `UnitCycleVarianceEnvelope`, `UnitCycleTApproximation`, `UnitCycleReference`, `unit_cycle_power_lower_bound`, `UnitCyclePowerLowerBoundResult` | not carried: they rest on a variance bound nobody can state; use a shared schedule or a coin when you have one unit |
| `SwitchbackAssignment`, `SwitchbackWindow`, `SwitchbackCalendar`; `FixedCountOrder`, `IndependentBernoulliOrder`, `SharedScheduleOrder`, `BernoulliWindowOrder`; `ParallelStudyEnvelope`, `SwitchbackStudyEnvelope`, `StudyEnvelope` | `incr.switchback.FixedCount`, `incr.switchback.Paired(shared=False)`, `Paired(shared=True)`, `incr.switchback.Coin`, each with `washout=`, `observe=`, `first_step=`, `step_length=` |
| `UnitComparison`, `PairwiseComparison`, `ComparisonResult`, `ComparisonResults`, `ComparisonUnavailable` | `incr.custom(column, fn)`; the function returns a dict |
| `impute`; `absorb_factor` | `missing=`, `covariate_missing=`; `covariate="store_id"` |
| `moments_from_summaries`; `to_frame` | `incr.Summary.from_stats`; `result.to_frame()` |
| `Normal`, `StudentTPrior`, `MixturePrior`, `RelativeLiftPrior` | `incr.bayes.Normal`, `StudentT`, `Mixture`, on the lift; `on="log_ratio"` for a bare `Normal` of today |
| `AlwaysValid`, `AsymptoticMean`, `SequentialModel`, `SequentialRegistration`, `SequentialCell`, `ScalarMeanModel`, `PredictivePrior`, `JointReveal`, `SequentialCompliancePolicy`, `sequential_definition_id`, `synthesise_metric`, `frame_observation_mapping` | `incr.Sequential` and the metrics' roles |
| `capture_sequential_snapshot`, `estimate_sequential`, `snapshot_from_json`, `SequentialSnapshot`, `declare_sequential_freeze`; `AsymptoticSequentialResult`, `AsymptoticSequentialEvidence` | `look.save(path)`, `incr.analyze(data, previous=incr.load(path), freeze=[...])`; the rows of the look |
| `PredeclaredAdjustment`, `fit_predeclared_adjustment` | not carried; subtract the adjustment and pass the column |
| `sample_ratio_mismatch`, `allocation_posterior_bands` | `result.sample_ratio`, `incr.health.arm_sizes`; `incr.health.by_day` |
| `confounding_sensitivity` | `incr.observational.sensitivity(result)` |
| `estimate_cate`, `Covariate`; `validate_cate`, `ClusterBootstrap`; `select_targeting_rule`, `targeting_rule` | `incr.targeting.fit`; `incr.targeting.validate`; `incr.targeting.rule` |
| `sitewide` | `incr.sitewide.impact` |
| `segment_heterogeneity`, `segment_contrast`, `segment_rollout_recommendation` | `incr.heterogeneity.test`, `.contrast`, `.rollout` |
| `select_exploratory_family`, `exploratory_family_exclusion` | not carried; give the metrics `role="secondary"` in one call |
| `estimate_policy_contrast`, `LoggedTrace`, `PolicyRegistry`, `TabularPolicy` | `incr.logged_policy.compare`, `.read`, `.Table` |
| `MetricTrends` | not carried; one group-by on the events table |

**The other modules**

| Today | New |
|---|---|
| `increment.errors`, every name; the same names in `increment.estimators` | `incr.IncrError` with `.code`, `.route`; `InvalidRequestError` is `incr.InvalidArgument`, `CapabilityError` and `UnsupportedRequestError` are `incr.Unsupported`, `DefinitionError` is `incr.InvalidDefinition`, `WireFormatError` is `incr.InvalidData` or `incr.StaleArtifact`; `IdentificationError` is `incr.InvalidData`. Warnings are `result.notes` |
| `increment.results`, every name | the columns of a row: `row.lift`, `row.lift_lower`, `row.diff`, `row.control`, `row.n_treatment`, `row.reason`, `row.finding`; the answers of `incr.heterogeneity`, `incr.targeting`, `incr.sitewide`, `incr.health` and `incr.logged_policy` have their own |
| `increment.assignment`: `compile_allocation(config).decide(...)`, `AllocationEvaluator`, `Decision`; `Membership`; `bandit_weights`, `BanditWeights` | `incr.assignment.compile(config).assign(...)`, `.assign_all(...)`, `.arms(...)`; `.holdout(...)`; `incr.assignment.bandit_weights` |
| `increment.dashboard`: `prepare_dashboard`, `render_dashboard`, `dashboard_html` and every other name | `incr.dashboard.show(data, spec, by=)`, `incr.dashboard.html(..., path=)`; `css=` for a look of your own; the page has the tables as CSV |
| `increment.store`: `ParquetResultsStore`, `WarehouseResultsStore`, `ResultsStore`, `Run`, `RunHandle`, `HistorySelector`; `DecisionLog`, `DecisionEvent`, `DecisionReference` | `incr.Store(folder)`, `incr.Store(con, schema=)` with `.save`, `.load`, `.runs`, `.history`; `.save(..., decided=, decided_by=)` |
| `increment.artifacts`, every name | not carried; `exposures.units(spec)` gives the table to write, `summary.save(path)` the totals |
| `increment.digest`, every name | not carried; nothing takes a digest |
| `increment.evidence`, every name | not carried; `incr.Summary.from_stats`, or an Ibis table |
| `increment.overlap`, `increment.query.overlap`, every name: `analyze_overlap`, `simulate_overlap`, the interaction scan, plans, feeds and captures | `incr.overlap.analyze`, `.scan`, `.simulate`, on one table with a column per experiment |
| `increment.query`: `panel_sql`, `summary_sql`; `build_panel_for_metric` | `incr.warehouse.sql(exposures, spec)`; `exposures.units(spec)` |
| `increment.tables`: `readout_table`, `estimates_to_readout`, `contrast_results_to_readout`; `trend_table` | `print(result)`, `result.to_frame()`; not carried, as `MetricTrends` |
| `increment.simulate`, every name | not carried; the generators serve this package's own tests |
| `increment.workflows`: `srm`, `health_check`, `trigger_rates`, `unit_counts`; `allocation_history`; `assignment_diagnostic` | `incr.health.check`; `incr.health.by_day`; `incr.switchback.check` |
| `planning_baseline`; `breakout_summaries`, `factor_summaries`, `export_moments`; `capture_sequential`, `sequential_snapshot` | `incr.Baseline.from_data`; `incr.summarize(data, spec, by=[...])` and `.save`; a look and its `.save` |
| `metrics`, `available_metrics`, `experiment_definition`, `compiled_decision_plan`; `materialize` | `definitions.metrics`, `definitions.spec(name)`; not carried, nothing is written to a warehouse but by `incr.Store` |
