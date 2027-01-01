# API: every question, with its call

You ran an experiment. Increment tells you what changed, how sure you can be, and whether what you set out to show has been shown.

You give it a table (polars, pandas or pyarrow) and say which columns matter. You get back a small table to read.

1. [Did it work?](api.md#1-did-it-work)
2. [Can I get a sharper answer?](api.md#2-can-i-get-a-sharper-answer)
3. [Does it work the same everywhere?](api.md#3-does-it-work-the-same-everywhere)
4. [Can we ship it?](api.md#4-can-we-ship-it)
5. [May I look before it ends?](api.md#5-may-i-look-before-it-ends)
6. [How many users do I need?](api.md#6-how-many-users-do-i-need)
7. [What if the events are in a warehouse?](api.md#7-what-if-the-events-are-in-a-warehouse)
8. [What if stores switch back and forth?](api.md#8-what-if-stores-switch-back-and-forth)
9. [How do I read, keep and share a result?](api.md#9-how-do-i-read-keep-and-share-a-result)
10. [What if I ask for something wrong?](api.md#10-what-if-i-ask-for-something-wrong)

Then: [everything else it does](api.md#everything-else-it-does), [the options](api.md#the-options), [what combines](api.md#what-combines), [the words in a result](api.md#the-words-in-a-result), and [moving from 0.1](moving.md). What a method cannot do is in [limitations](limitations.md).

Outputs are what a Python prompt shows. Shares, rates and margins are fractions: `0.05` is 5%.

<details>
<summary>The example table, <code>df</code>: 20,000 users, one row each. Run this first to follow along.</summary>

```python
from datetime import timedelta
import numpy as np
import polars as pl
import increment as incr

rng = np.random.default_rng(7)
n = 20_000
treated = rng.random(n) < 0.5
pre_revenue = rng.gamma(2, 15, n)  # last month's spend, which predicts this month's
orders = rng.poisson(1.2 + 0.05 * treated)
spend = 5 + 0.6 * pre_revenue + treated + rng.normal(0, 10, n)
df = pl.DataFrame(
    {
        "user_id": np.arange(n),
        "variant": np.where(treated, "treatment", "control"),
        "country": rng.choice(["us", "eu", "apac"], n, p=[0.5, 0.3, 0.2]),
        "enrolled_on": np.datetime64("2025-03-01") + np.arange(n) // 1000 * np.timedelta64(1, "D"),
        "revenue": np.where(orders > 0, spend, 0).clip(0),
        "orders": orders,
        "purchased": orders > 0,
        "refunded": rng.random(n) < 0.031,
        "pre_revenue": pre_revenue,
    }
)
```

</details>

## 1. Did it work?

```python
incr.analyze(
    df,
    arm="variant",
    control="control",
    unit="user_id",
    metrics=[  # without unit=, repeated users are not noticed
        incr.mean("revenue"),  # average per user
        incr.ratio("revenue", "orders"),  # total revenue over total orders
        incr.conversion("purchased"),  # share of users
    ],
)
```
```text
metric          arm        control  treatment  effect  effect_lower  effect_upper  p_value   finding
revenue         treatment  16.2405  17.1514    0.0561  0.0268        0.0862        0.000139  higher
revenue/orders  treatment  13.5079  13.6649    0.0116  -0.0161       0.0402        0.416     inconclusive
purchased       treatment  0.6992   0.7142     0.0214  0.0033        0.0398        0.0201    higher
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

One row per metric. A `lift` is relative to control: revenue rose 5.6%, and any lift from 2.7% to 8.6% fits the data. `finding` is the conclusion in one word; `higher` and `lower` are conclusions too, and with `better=` on the metric they read `better` or `worse`; `inconclusive` means not settled, not "no effect". Below about 2,100 conversions per arm a conversion is [tested exactly](guides/small-samples.md), so its `p_value` can differ from the textbook one, which is that of `incr.mean("purchased")`.

That shows what changed. To ask whether you can ship, say what has to be true on the metrics: a primary, and a guardrail with a margin ([Can we ship it?](api.md#4-can-we-ship-it)). An estimate inside a limit does not show that the limit holds. The margin tests that.

## 2. Can I get a sharper answer?

If you know something about each user from before the experiment, name it as the `covariate` (this is CUPED).

```python
incr.analyze(
    df,
    arm="variant",
    control="control",
    metrics=[
        incr.mean("revenue"),
        incr.mean("revenue", covariate="pre_revenue", name="revenue_adjusted"),
    ],
)
```
```text
metric            arm        control  treatment  effect  effect_lower  effect_upper  p_value   finding
revenue           treatment  16.2405  17.1514    0.0561  0.0268        0.0862        0.000139  higher
revenue_adjusted  treatment  16.2405  17.1514    0.0648  0.0392        0.0910        4.11e-07  higher
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

The arm averages stay; the interval of the effect is 13% narrower, from the same users. Choose beforehand which of the two rows you will act on. A category such as `country`, or a list of columns, works too: [covariates](guides/covariates.md).

## 3. Does it work the same everywhere?

```python
by_country = incr.analyze(
    df,
    arm="variant",
    control="control",
    by="country",
    metrics=[
        incr.mean("revenue", better="higher"),  # with a good side, a finding reads better or worse
    ],
)
by_country
incr.heterogeneity.contrast(by_country, "apac", "us")
```
```text
metric   segment  arm        control  effect  effect_lower  effect_upper  p_value  finding
revenue  apac     treatment  16.1243  0.0711  0.0067        0.1397        0.03     better
revenue  eu       treatment  16.0687  0.0544  0.0009        0.1107        0.0464   better
revenue  us       treatment  16.3869  0.0513  0.0105        0.0936        0.0132   better
effects are lifts, relative to control; 95% intervals
revenue, treatment: the effect in apac is not shown to differ from that in us, lift 0.0189 (-0.0534 to 0.0966, confidence 0.95)
```

Each row is a segment on its own. They are selected together, so that about 10% of the ones reported as changed are false alarms, [more with skewed values in unequal arms](guides/segments.md). That `apac` shows the larger lift does not show that it *is* larger: ask for the difference, as in the last line, or for all segments at once with [`incr.heterogeneity.test`](guides/segments.md).

## 4. Can we ship it?

Say beforehand what has to be true: revenue goes up, and refunds do not rise by more than one percentage point.

```python
half = incr.Randomized(allocation={"control": 0.5, "treatment": 0.5})
spec = incr.Spec(
    arm="variant",
    control="control",
    unit="user_id",
    design=half,
    metrics=[
        incr.mean("revenue", role="primary", better="higher"),
        incr.conversion("refunded", role="guardrail", better="lower", margin_diff=0.01),
        incr.conversion("purchased", role="secondary", better="higher"),
    ],
)
spec.save("plan.spec")  # before the first user enters
result = incr.analyze(df, incr.load("plan.spec"))  # when the experiment is over
result
```
```text
metric     arm        control  treatment  effect   effect_lower  effect_upper  scale  confidence  p_value   finding
revenue    treatment  16.2405  17.1514    0.0561   0.0268        0.0862        lift   0.95        0.000139  better
refunded   treatment  0.0317   0.0309     -0.0009  -0.0049       0.0032        diff   0.9         5.9e-06   no_worse
purchased  treatment  0.6992   0.7142     0.0214   0.0033        0.0398        lift   0.95        0.0201    better
decision: pass
arm sizes: consistent with each unit drawn on its own at these shares
```

`pass` means that every primary is `better`, every guardrail is `no_worse` than its margin, and the arm sizes fit the plan; otherwise the verdict is `block` or `not_evaluated`, with its reasons and the metrics they are about. A guardrail whose whole interval lies beyond its margin is `worse`. One whose estimate is inside the margin while its interval reaches beyond it is `inconclusive`, and blocks: the [quickstart](guides/quickstart.md#5-when-it-does-not-pass) shows one. With several treatment arms every arm has to pass; `result.decision.arms["green"]` is the verdict of one, so to ask which of several headlines wins, read `decision.arms` and not `decision.verdict`. Picking an arm that passes is honest for the primaries, which share `alpha` over all arms together. A guardrail is tested at `alpha` in each arm, so the more arms there are, the likelier one passes by luck: with four arms that each lose exactly the margin, some arm passed in 15% of experiments. Secondaries inform and never decide. A `Spec` holds the keywords of `analyze` as one value.

The file of a plan holds when it was saved. A result made with the loaded plan, and nothing beside it, keeps that moment, and prints it once you load the result; without such a file it prints that nothing shows when the plan was made. The files say so; they do not prove it.

## 5. May I look before it ends?

Stopping an ordinary result when it looks good gives far more false alarms than 5%. Declare the looks, and you may stop at any of them.

```python
plan = spec.replace(
    exposed="enrolled_on",
    metrics=[incr.mean("revenue", role="primary", better="higher")],
    sequential=incr.Sequential(method="asymptotic", expected_units=20_000),
)
ten_days = df.filter(pl.col("enrolled_on") <= pl.date(2025, 3, 10))  # complete days only
look = incr.analyze(ten_days, plan)
look
look.save("checkout-2025-03-10.look")
look = incr.analyze(
    df, previous=incr.load("checkout-2025-03-10.look")
)  # any later look: the plan comes with it
```
```text
metric   arm        effect  effect_lower  effect_upper  finding
revenue  treatment  0.0765  0.0112        0.1462        better
effects are lifts, relative to control; 95% intervals
decision: pass
arm sizes: consistent with each unit drawn on its own at these shares
```

The interval is wider than an ordinary one. Pass every user so far, once their outcomes no longer change; `previous=` checks that the earlier ones are as they were. `"asymptotic"` starts at 20 users per arm, and takes longer for [skewed data in unequal arms](guides/looks.md); for conversions `method="exact"` holds at every look, at the price of more users. Keep a file for each look: when an order is corrected, [you go back to the one before](guides/looks.md).

## 6. How many users do I need?

```python
revenue = incr.Baseline.from_data(df, incr.mean("revenue"))  # users like those you will enroll
incr.sample_size(revenue, lift=0.03)  # to detect +3%, 80% of the time
incr.mde(revenue, n_control=10_000)  # the smallest lift 10,000 per arm detects
incr.power(incr.Baseline.conversion(0.10), lift=0.10, n_control=10_000)  # a 10% rate, from memory
```
```text
Plan(n_total=37142, n_control=18571, n_treatment=18571, lift=0.03 (+3%), power=0.8, alpha=0.05,
     alternative='two-sided', pilot_units=20000)
Plan(n_total=20000, n_control=10000, n_treatment=10000, lift=0.0411 (+4.11%), power=0.8, alpha=0.05,
     alternative='two-sided', pilot_units=20000)
Plan(n_total=20000, n_control=10000, n_treatment=10000, lift=0.1 (+10%), power=0.6349, alpha=0.05,
     alternative='two-sided')
```

`n_total` counts all arms. Pass a `spec` and `metric=` to size a metric for the test it will get there: its share of `alpha`, its margin, its looks. From a table with a row per user and day, `from_data` takes `date=` and `exposed=`. [Planning](guides/planning.md) has clusters, segments, percentiles and monitored experiments.

With `traffic=`, which is `incr.Traffic.weekly(<users new to the experiment a week>)` or `incr.Traffic.from_data(<visits>, unit=<a column>, date=<a column>)`, a plan also says how many days the experiment takes, and `incr.power` and `incr.mde` take `weeks=` in place of a size. A baseline read from such a table of days, or from an `incr.Exposures`, then plans on the users of a run of that length, so `traffic=` changes the size too: [how many days](guides/planning.md#how-many-days). `incr.Traffic` is experimental: its keywords may change in a release, as with every name but `analyze`, the results, the three solvers and the errors.

## 7. What if the events are in a warehouse?

Say who was exposed, and what to measure on them afterwards. The tables are [Ibis](https://ibis-project.org) tables; one query is sent. For means, conversions and ratios only totals come back, except a covariate with whole clusters, which fetches a row per cluster; percentiles, several covariates, a category as covariate and looks fetch a row per user ([how much that is](guides/warehouse.md)).

<details>
<summary>The same users as two warehouse tables, in DuckDB</summary>

```python
import ibis

con = ibis.duckdb.connect()
day = pl.col("enrolled_on").cast(pl.Datetime) + timedelta(hours=9)
_ = con.create_table("exposures", df.select("user_id", "variant", "country", exposed_at=day))
before = df.select("user_id", amount="pre_revenue", purchased_at=day - timedelta(days=5))
after = (
    df.filter(pl.col("purchased"))
    .select(
        "user_id",
        amount=pl.col("revenue") / pl.col("orders"),
        purchased_at=day + timedelta(days=3),
        copies=pl.int_ranges(0, "orders"),
    )
    .explode("copies")
    .drop("copies")
)
visitor = before.head(1).with_columns(
    user_id=-pl.col("user_id") - 1, purchased_at=pl.datetime(2025, 4, 2)
)
_ = con.create_table("purchases", pl.concat([before, after, visitor]))
```

</details>

```python
purchases = incr.measure.Events(con.table("purchases"), time="purchased_at")
exposures = incr.Exposures(
    con.table("exposures"),
    unit="user_id",
    arm="variant",
    exposed="exposed_at",
    start="2025-03-01",
    end="2025-03-20",
    observed_through="2025-04-02",
    measures={
        "revenue": incr.measure.total(purchases, "amount", days=14),
        "orders": incr.measure.count(purchases, days=14),
        "purchased": incr.measure.occurred(purchases, days=14),
        "pre_revenue": incr.measure.total(purchases, "amount", pre_days=14),
    },
)
incr.analyze(
    exposures,
    control="control",
    metrics=[
        incr.mean("revenue", covariate="pre_revenue"),
        incr.ratio("revenue", "orders"),
        incr.conversion("purchased"),
    ],
)
```
```text
metric          arm        control  treatment  effect  effect_lower  effect_upper  p_value   finding
revenue         treatment  16.2405  17.1514    0.0648  0.0392        0.0910        4.11e-07  higher
revenue/orders  treatment  13.5079  13.6649    0.0116  -0.0161       0.0402        0.416     inconclusive
purchased       treatment  0.6992   0.7142     0.0214  0.0033        0.0398        0.0201    higher
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

The numbers are those of questions 1 and 2. `days=14` is the day of exposure and the 13 after it; a user whose 14 days are not over by `observed_through`, the last day your events are complete, is left out and counted. [Warehouse](guides/warehouse.md) has the other measures, definitions kept in YAML, and results by day.

## 8. What if stores switch back and forth?

When users of one store affect each other, the store takes turns: treated for a while, then not. Draw the schedule before you start, run it, and pass it as the design.

```python
law = incr.switchback.Paired(
    shared=False, washout=1, observe=3
)  # hours: drop 1 after each switch, keep 3
stores = [f"store-{k}" for k in range(1, 13)]
schedule = incr.switchback.draw(
    law, units=stores, cycles=20, seed=7, control="control", unit="store"
)
schedule.to_frame().head(2)  # hand this to whoever switches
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
metric  arm        control   effect  effect_lower  effect_upper  p_value  finding
orders  treatment  110.6333  2.9792  0.8099        5.1485        0.014    better
effects are differences, in the metric's units; 95% intervals
```

The effect is a difference: about three more orders per kept window of three hours. [Switchbacks](guides/switchbacks.md) has other schedules, timestamps, and how many stores you need.

## 9. How do I read, keep and share a result?

```python
row = result.row(metric="revenue")
row.lift, row.lift_lower, row.lift_upper  # also row.diff, row.p_value, row.n_treatment, ...
result.decision
incr.explain("no_worse")  # any column of a result, finding, reason, note or refusal code
```
```text
(0.05608468695155234, 0.026849247394580562, 0.08615248912480689)
Decision(verdict='pass', reasons=(), metrics={}, arms={'treatment': Verdict(verdict='pass', reasons=(), metrics={})})
"Any loss is shown to stay within the metric's margin, which proves no gain."
```
```python
frame = result.to_frame()  # at most 12 columns; detail="full" has them all
result.save("checkout.result")  # incr.load("checkout.result") gives it back, with its spec
incr.dashboard.html(
    df, spec, path="checkout.html", parts=["readout", "report"]
)  # the readout and the report; .show(df, spec) in a notebook
# in a notebook: the effects with their intervals drawn
table = incr.dashboard.table(result, symbols={"revenue": "$"})
```

For a slide, copy the Readout's table, which says `+5.6%` and not `0.0561`; the Report has every number as CSV. `incr.dashboard.table` is that table, with interval bars, for a notebook. The dashboard needs `pip install "increment[dashboard]"`.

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
Every refusal is an `incr.IncrementError` with `code`, `field`, `value`, `allowed`, `reason` and `route`. Thin data is no refusal: that row has no numbers, its `reason` says why, and the other rows stand.

## Everything else it does

| Your question | You write | More |
|---|---|---|
| **About a metric** | | |
| Did the slow requests get faster? | `incr.quantile("latency_ms", 0.9)` | [percentiles](guides/percentiles.md) |
| Did people come back in week two? | `incr.retention("active", band=(7, 14))` | [days](guides/days.md) |
| What did they spend in their fourth week? | `incr.mean("spent", band=(21, 28))`; in a warehouse `incr.measure.total(payments, "amount", band=(21, 28))` | [days](guides/days.md) |
| Does the effect fade? | a row for each week, `incr.mean("spent", band=(7 * k, 7 * k + 7))`; the last week against the first, in amounts `incr.mean("change")` and in lifts `incr.ratio("week_4", "week_1")` | [days](guides/days.md) |
| Do a few huge orders drown the rest? | `incr.mean("revenue", cap=500)`, a cap fixed beforehand | [caps](guides/caps.md) |
| What does an empty value mean? | `missing="zero"` or `missing="skip"` on the metric; without it, a gap refuses the call | [options](api.md#the-options) |
| Can I use several covariates, a category, a model's prediction? | `incr.mean("revenue", covariate=["pre_revenue", "country"])` | [covariates](guides/covariates.md) |
| How likely is it that treatment is better? | `incr.mean("revenue", better="higher", prior=incr.bayes.Normal(0, 0.05))` | [priors](guides/priors.md) |
| Can I use my own statistic? | `incr.custom("orders", my_function)` | [your own statistic](guides/custom.md) |
| **About the experiment** | | |
| Whole stores were assigned, not users | `design=incr.Randomized(cluster="store_id")`; nothing in the data tells that it is missing, and without it chance looks like an effect | [small samples](guides/small-samples.md) |
| Only users who saw the page can react | `incr.Exposures(..., trigger=incr.measure.occurred(views))` | [warehouse](guides/warehouse.md) |
| Where do users drop off on the way to buying? | `incr.funnel("viewed", "carted", "bought")` over measures that follow each other: `incr.measure.occurred(log, days=7, after=viewed)` | [warehouse](guides/warehouse.md) |
| We could only encourage people | `design=incr.Encouragement(uptake="clicked", exclusion="...")` | [encouragement](guides/encouragement.md) |
| People chose for themselves | `design=incr.Observational(adjust=["tenure_days", "plan"])` | [not randomized](guides/not-randomized.md) |
| Which of two rankers do users choose from? | `incr.analyze(df, unit="user", arm="ranker", control="current", design=incr.Interleaved(first_picks={"current": 5012, "new": 4988}), metrics=[...])` | [interleaving](guides/interleaving.md) |
| How does it develop day by day? | `trend="cumulative"` | [days](guides/days.md) |
| Is the data in order? | `incr.health.check(df, spec)` | [data checks](guides/health.md) |
| **Beyond one result** | | |
| Does the effect differ, and where does it pay? | `incr.heterogeneity.test(by_country)`, `incr.heterogeneity.rollout(by_country, cost_diff=0.60)` | [segments](guides/segments.md) |
| Whom should we treat? | `incr.targeting.rule(df, spec, metric="revenue", vary_by=["pre_revenue"], fraction=0.4)` | [targeting](guides/targeting.md) |
| What will users be worth later, from what they did early on? | `incr.surrogate.fit(past, outcome="revenue_180d", short_term=["revenue_14d", "bought_14d"], missing="skip")`, on past users, of whom the recent ones have no outcome yet. It gives an `Index`: `print` it for each column's weight and the past users' mean and spread of it, or `.to_frame(of="tenths")`, to see where a straight line fits them badly; `.save(path)` keeps it, and `.score(df)` adds it as a column for work per user, such as [targeting](guides/targeting.md) | [long-term](guides/long-term.md) |
| I already have a model that predicts it | `incr.surrogate.scored("predicted_ltv", outcome="revenue_180d")` | [long-term](guides/long-term.md) |
| Did the index hold on past experiments? | `incr.surrogate.check(index, {"checkout_2025": df_2025, "banner_2026": df_2026}, spec=incr.Spec(arm="arm", control="control"), better="higher")`, on experiments that ran until the outcome was seen. It gives an `IndexCheck`: `print` it for each experiment's gap between the outcome's effect and the index's, each treatment arm's where it has several, how often their calls agree, and from three experiments on the average gap. `.arms` has each treatment arm, `.to_frame()` each experiment, `.to_frame(of="tenths")` each tenth of the index, 0 (the lowest) to 9, in each experiment, `.uneven()` the number of experiments whose tenths differ beyond chance and the number that have tenths to compare, counting a tenth with 50 users or more in each arm, `.pooled("lift")` or `.pooled("diff")` the average, `.new_gap("lift")` or `.new_gap("diff")` the allowance for where a new experiment's gap may fall, from four experiments on, and `+` joins two checks of one index. `index.with_check(check)` makes the long-term row say what was found | [long-term](guides/long-term.md) |
| Do other users still look like the ones the index was fitted on? | `incr.surrogate.check_users(index, users)`, on users whose outcome is known and whom the index was not fitted on. It gives a `UsersCheck`: `print` it for the level, mean outcome over mean index less one, with its interval; each weight fitted again beside the index's; and the users in tenths of the index. `.to_frame()` makes the weights a table and `.to_frame(of="tenths")` the tenths | [long-term](guides/long-term.md) |
| What will the experiment do to it, from the first days? | `incr.analyze(df, metrics=[incr.long_term(index)], arm="arm", control="control")`: the arms' mean index, with the error of the weights added, and the finding `reported`; give it `role=` and it decides like any metric, and the verdict says that it rests on a prediction. With `sequential=incr.Sequential(method="asymptotic", ...)` it is read at every look, the weights' error included. It holds if the change reaches the outcome only through the index's columns, the weights are what moving a column does, the outcome is a straight line in them and these users are like the past ones; `not_checked` says no past experiment has shown that, and `checked` says how much larger the outcome's treatment-to-control ratio was than the index's in past experiments, from three experiments on in how many of them the gap differs between tenths of users by the index, and in how many arms the gap is beyond its own error. Where the finding is `better`, `worse`, `no_worse`, `higher` or `lower`, the verdict also says how much the outcome's effect may differ from the prediction before the row's interval reaches zero, or its margin, beside the gaps of past experiments and whether those are enough to get there, that the gap depends on the index, or that too few of those experiments can show whether it does; in full detail `tipping_gap` gives that amount, the ratio less one for a lift and the difference for a diff, and is empty where the interval already holds the null. In full detail `furthest_input` names the column whose mean in control lies furthest from its mean among the past users, and `furthest_input_shift` says by how many of their standard deviations; both are empty for a column you scored. `inputs_shift` is the same for all the columns at once, less what chance alone gives; it is empty for a column you scored | [long-term](guides/long-term.md) |
| What is it worth for the whole site? | `incr.sitewide.impact(result, metric="revenue", site_total=5_000_000)` | [sitewide](guides/sitewide.md) |
| Do two experiments disturb each other? | `incr.overlap.analyze(df, arms=["checkout", "banner"], controls=["off", "off"], metrics=[...])` | [overlap](guides/overlap.md) |
| Would another policy have earned more? | `incr.logged_policy.compare(trace, target=new, reference=old)` | [logged policies](guides/logged-policies.md) |
| Which arm does this user get? | `incr.assignment.compile(config).assign("checkout", "user-42")` | [assignment](guides/assignment.md) |
| Where should a bandit send traffic? | `incr.assignment.bandit_weights(df, arm="model", metrics=[incr.mean("cost")], minimize="cost")`, on a row for each unit, or on each arm's sums without the keywords of a table | [assignment](guides/assignment.md) |
| I only have averages, not users | `incr.Summary.from_stats(stats, metrics=[incr.mean("revenue")])`, then `analyze` it | [summaries](guides/summaries.md) |

## The options

A unit is what was assigned to an arm: a user, a device, a store. Column names are text. "Required" says when leaving an option out is refused.

**`incr.analyze(data, spec=None, *, ...)`.** `data` is a dataframe or an Ibis table with one row per user (or per user and day, or per user and ranker with `incr.Interleaved(...)`), an `incr.Exposures`, or a summary. The other keywords are also those of `incr.Spec(...)`; a keyword the spec already sets is refused.

| Keyword | Values | Default | Required |
|---|---|---|---|
| `metrics` | a list of metrics with different names | | always |
| `arm`, `control` | the column of arms; the arm the others are compared with, which can be any arm. `incr.summarize` takes `control` but does not need it | | always where arms are compared, unless `data` or `design` names them |
| `unit` | the column of user ids | every row is one unit | with `date=`, `sequential=` or `incr.Interleaved` |
| `by` | one column to split by, known before the experiment | no split | |
| `design` | `incr.Randomized(...)`, a switchback schedule, `incr.Encouragement(...)`, `incr.Observational(...)`, `incr.Interleaved(...)` | `incr.Randomized()` | |
| `alpha` | the chance of a false alarm, shared by the primaries and arms | `0.05` | |
| `alternative` | `"two-sided"`; `"greater"` or `"less"` looks for a change in that direction only, in every metric without a margin | `"two-sided"` | |
| `fdr` | the share of false alarms allowed among selected secondaries | `0.10` | |
| `segment_correction`, `segment_fdr` | how segments are selected: `"fdr"`, `"bonferroni"`, `"none"`; the share for `"fdr"` | `"fdr"`, `0.10` or with looks what `fdr` is; with `trend=` or an encouragement `"none"`; with `"asymptotic"` looks `"bonferroni"` | |
| `exposed` | the column of when a unit entered | | with `sequential=`, `trend=`, `days=`, `band=`, `incr.retention` |
| `date` | the column of each row's day, when rows are per user and day. A user without any row [is not counted](guides/days.md) | | with `trend=`, `days=`, `band=`, `incr.retention` |
| `trend` | `"cumulative"`, `"daily"` or `"completed"`: a row per day, to watch | one row | |
| `sequential` | `incr.Sequential(...)`: a plan of several looks | one look | |
| `previous`, `freeze` | the look before; metrics that keep to its units from now on. Only for `analyze` | | `previous` from the second look on |

**A metric:** `incr.mean(column)`, `incr.ratio(numerator, denominator)`, `incr.conversion(column)` for true/false or 0/1, `incr.retention(column, band)`, `incr.quantile(column, q)`, `incr.custom(column, fn)`, `incr.long_term(index)` for what an index of short-term columns expects in the long term. `incr.long_term` takes `name` (by default `"<outcome> (predicted)"`), `description`, one `covariate` from before exposure (one of the index's own serves), `missing` for every column of the index at once, `days`, `role`, `better` and a margin.

| Keyword | Values | Default |
|---|---|---|
| `name` | what its row is called | the column, or `numerator/denominator` |
| `description` | what it measures, in your words. The dashboard shows it when a reader clicks the metric | the dashboard says it from the options |
| `role` | `"primary"` and `"guardrail"` decide, `"secondary"` informs | reported as it is, and decides nothing |
| `better` | `"higher"` or `"lower"`; required for a guardrail, and for a primary to `pass` | findings read `higher` or `lower` |
| `margin_lift`, `margin_diff` | the loss you accept, as a fraction of control or in the metric's units. A guardrail needs one of them; any other metric with one is tested for being no worse, too, instead of for a change | |
| `covariate` | a column known before the experiment, or a list | |
| `missing` | an empty value `"refuse"`s the call, counts as `"zero"`, or the unit is left out: `"skip"`, and a note counts them | `"refuse"` |
| `covariate_missing` | an empty covariate `"refuse"`s the call, or is filled: `"indicator"`, `"mean"`, `"zero"` ([which one](guides/covariates.md)) | `"refuse"` |
| `cap`, `floor` | limits on a unit's value, for a mean | |
| `days` | count only so many days, the day of exposure first. In a warehouse the measure has this option | every day |
| `band` | count from one day up to another: `band=(21, 28)` is days 21 to 27, the day of exposure being 0; the second number is the first day left out, and `band=21` day 21 and every later one. For a mean, a ratio, a custom metric and retention; a conversion from a later day on is retention. In a warehouse the measure has this option | every day |
| `method` | `"exact"`: a conversion is always tested exactly | exact below about 2,100 conversions per arm |
| `prior` | `incr.bayes.Normal(mean, sd)`, `incr.bayes.StudentT(df, scale)`, `incr.bayes.Mixture(weights, means, sds)` | |
| `takes` | for `incr.custom`: `"arms"`, or `"units"` for a function that needs everyone at once | `"arms"` |

`incr.funnel(*steps)` takes measures that follow each other and gives, for each step, its share of all users, then the rate from each step to the next. `role`, the margins, `method` and `prior` reach the last share only; `better`, `covariate`, `covariate_missing` and `missing` reach every row. It takes no `name`, `description`, `cap`, `floor`, `days` or `band`: the measures set their days; the rest is not taken.

**`incr.Randomized(...)` and `incr.Sequential(...)`**

| Keyword | Values | Default |
|---|---|---|
| `allocation` | arm to planned share, control included | not declared, so arm sizes are not checked and nothing can `pass` |
| `scheme` | how units were drawn, written only when it was not each on its own: `"blocked"`, `"fixed_counts"`, `"quota"` or `"adaptive"`, whose arm sizes no test here can check | `"independent"`: each unit drawn on its own, at shares that did not change |
| `cluster` | the column of the groups that were assigned as a whole | units were assigned |
| `method` | `"exact"` for conversions; `"asymptotic"` for means, ratios and conversions. Each treatment arm is compared with control | required |
| `expected_units` | about how many users you expect in control and one treatment arm together: where the interval of each comparison is narrowest. `incr.sample_size(...)` finds it, and gives fewer for skewed values in unequal arms, where a look leaves some out | required to analyze with `"asymptotic"` |
| `baseline_rate` | the control rate you expect; it changes power, not validity | for `"exact"` |
| `segments` | the values of the `by=` column, fixed before the first look: `{"country": ["us", "eu"]}` | |
| `looks` | how many looks you plan; read only when sizing | `14` |

## What combines

"no" is refused before any data is read, with the way around it.

| | mean | ratio | conversion | retention | quantile | custom | long_term |
|---|---|---|---|---|---|---|---|
| `covariate=` | yes | yes | yes | yes | no | no | yes |
| `role="primary"` or `"secondary"` | yes | yes | yes | yes | yes | no | yes |
| `role="guardrail"` | yes | yes | yes | yes | no | no | yes |
| `alternative="greater"` | yes | yes | yes | yes | no | yes | yes |
| `cap=` | yes | no | no | no | no | no | no |
| `days=` | yes | yes | yes | no | no | yes | yes |
| `band=` | yes | yes | no | yes | no | yes | no |
| `prior=` | yes | yes | yes | yes | yes | no | no |
| `by=` | yes | yes | yes | yes | no | yes | yes |
| `trend=` | yes | yes | yes | yes | no | yes | no |
| `Randomized(cluster=)` | yes | yes | yes | yes | no | no | no |
| `Randomized(cluster=)` with looks | no | no | no | no | no | no | no |
| `prior=` with looks | no | no | no | no | no | no | no |
| `covariate=` of several columns with looks | no | no | no | no | no | no | no |
| `margin_diff=` with `Sequential(method="exact")` | no | no | no | no | no | no | no |
| `Sequential(method="exact")` | no | no | yes | yes | no | no | no |
| `Sequential(method="asymptotic")` | yes | yes | yes | yes | no | no | yes |
| `Encouragement(...)` | yes | no | yes | no | no | no | no |
| `Observational(...)` | yes | no | yes | yes | no | no | no |
| `Interleaved(...)` | yes | no | yes | no | no | no | no |
| a switchback schedule | yes | yes | yes | no | no | no | no |

Looks take no `prior=`: drop it, or analyze once at the end. Looks take one covariate at most: keep one column, or analyze once at the end. At looks with `Sequential(method="exact")` a guardrail takes `margin_lift=`, not `margin_diff=`; `method="asymptotic"` keeps a margin in points. `incr.heterogeneity` takes no result with looks: run `incr.analyze(..., by=...)` without `sequential=`, then compare the segments of that result, once, at the end fixed beforehand.

Some options exclude each other: `method="exact"` takes no covariate, prior or cluster; whole clusters take a covariate only as numbers, without `"indicator"`, no `trend=` and no looks, and a window (a measure's `days=`, or `band=`) or retention only from a warehouse; an encouragement read once takes `band=` only on a warehouse measure; `trend=` takes no cap, and a covariate only from a warehouse. Whole clusters are read once, at an end fixed beforehand.

A step of `incr.funnel` is a conversion and the rate between two steps a ratio, so they combine as those columns say. A rate that refuses refuses the call: with exact looks, or an encouragement with `exclusion=`, then name the shares alone, with `incr.conversion`.

`traffic=` and `weeks=` of a plan work with whatever the three solvers size, with or without looks. They are refused for whole clusters, a switchback and two segments sized together, which have no days, and the traffic cannot be read from a `Summary` or an `Exposures`.

## The words in a result

What all rows share is printed once, under the table: the `scale` and the `confidence`. `reason` is printed when a row has one. `result.to_frame()` always has these columns.

| Word | Means |
|---|---|
| `control`, `treatment` | each arm's plain average, ratio or rate; where people chose for themselves, the averages after adjustment, with the plain ones as `unadjusted_control` and `unadjusted_treatment` in full detail |
| `effect` | the estimate, on the scale named beside it or under the table |
| `effect_lower`, `effect_upper` | the ends of the interval: every effect between them still fits the data |
| `scale` | what the effect is: `lift`, `diff`, or `own` for a statistic of your own |
| `lift` | treatment over control minus one, so 0.05 is 5% more |
| `diff` | treatment minus control, in the metric's units |
| `confidence` | how often an interval made this way covers the truth. A guardrail and a one-sided test show 0.9 at `alpha=0.05` with both ends, each of which fails in 5%, and 0.95 with one end. It is higher where the level is divided among several rows, and at a look where both ends share the level, as with the exact method. A two-sided row with one end, as a conversion that nobody in control has, shows 0.975 at `alpha=0.05`, and 0.95 at a look |
| `p_value` | how often chance alone would give a result at least this far from no effect, or from the margin of a metric that has one. It is not the chance that there is no effect. In a conversion tested exactly, 2e-09 or less means at most that |
| `finding` | `higher`, `lower` are conclusions given when the metric does not say which way is good, and `better`, `worse` when it does (`worse` with a margin means beyond it); `no_worse`; `inconclusive`; `unavailable`; `monitoring` for a row of one day; `reported` for your own statistic and for a long-term row without a role |
| `reason` | why a number on the row is missing |
| `decision` | `pass`, `block` or `not_evaluated`, with its `reasons`, the `metrics` of each, and the same for each treatment arm in `arms`. A call with `by=` or `trend=` never decides |
| arm sizes | whether the arms have the shares planned: `consistent`, `mismatch` or `unavailable`. With `exposed=` it is made at the end of every day, so a share that was raised on the way is a `mismatch` too. The check may be repeated daily and raises a false alarm once in 1,000 experiments |
| `estimand` | whose effect, under an encouragement: `itt` of being encouraged, `late` of taking it up; `unadjusted` where people chose their arm and nothing is adjusted for |

`incr.explain(word)` gives a sentence for every column of a result, also those of full detail, and for every finding, reason, note and refusal, with what to do about it. It does not explain the columns of a check's tables.

Four rules hold everywhere:

1. A question is a lowercase call on your data; what you declare and what you get back are capitalized: `incr.analyze`, `incr.Spec`, `incr.Result`.
2. An option sits on the thing it is about: on the metric, on the design, or on the call.
3. `lift` is always relative and `diff` always in the metric's units, also in `margin_lift`, `margin_diff` and in sizing.
4. A row without a number has a `reason`. A call that makes no sense is refused, with what to write.

## Compatibility policy

This is an alpha. Names, defaults and numbers can change with any release before 1.0; [release history](reference/release-history.md) says what did. Pin the version you decide with. A saved file names the release and format that wrote it, and a release that cannot read it refuses it.
