# From a warehouse

You name the table that says who saw what, and the events that say what followed. Increment sends one query and writes nothing. For most metrics only totals come back; [some fetch a row per user](#what-is-fetched).

```bash
pip install "increment[warehouse]" "ibis-framework[duckdb]" "duckdb<2" polars
```

For another warehouse take its backend in place of DuckDB's, such as `"ibis-framework[postgres]"`. With DuckDB 2 the YAML definitions and the store fail, as Ibis does not know it yet.

<details>
<summary>The example: an <code>exposures</code> and a <code>payments</code> table in DuckDB</summary>

```python
import ibis
import polars as pl

import increment as incr

con = ibis.duckdb.connect()
_ = con.raw_sql("""
CREATE TABLE exposures AS SELECT i AS user_id, CASE WHEN i % 2 = 0 THEN 'old' ELSE 'new' END AS arm,
  CASE WHEN i % 3 = 0 THEN 'us' ELSE 'eu' END AS country,
  TIMESTAMP '2025-03-03' + INTERVAL 1 MINUTE * (i * 7 % 7200) AS seen_at FROM range(4000) t(i);
CREATE TABLE payments AS SELECT i AS payment_id, i % 4000 AS user_id, 5.0 + i % 4000 % 40 + i % 7 AS amount,
  TIMESTAMP '2025-02-24' + INTERVAL 1 MINUTE * (i * 7919 % 28800) AS paid_at FROM range(24000) t(i);
UPDATE payments SET amount = amount + 3 FROM exposures e
  WHERE e.user_id = payments.user_id AND arm = 'new' AND paid_at > seen_at;
""")
```

</details>

```python
payments = incr.measure.Events(con.table("payments"), time="paid_at")
data = incr.Exposures(
    con.table("exposures"),
    unit="user_id",
    arm="arm",
    exposed="seen_at",
    start="2025-03-03",
    end="2025-03-07",
    observed_through="2025-03-14",
    measures={
        "spend": incr.measure.total(payments, "amount", days=7),
        "spend_before": incr.measure.total(payments, "amount", pre_days=7),
        "paid_later": incr.measure.occurred(payments, band=(3, 7)),
    },
)
plan = incr.Spec(
    control="old",
    metrics=[
        incr.mean("spend", covariate="spend_before"),
        incr.conversion("paid_later"),
    ],
)
incr.analyze(data, plan)
```
```text
metric      arm  control  treatment  effect   effect_lower  effect_upper  p_value   finding
spend       new  52.6350  59.9330    0.1242   0.0896        0.1598        2.33e-13  higher
paid_later  new  0.8940   0.8935     -0.0006  -0.0218       0.0211        0.982     inconclusive
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

| Measure | A user's value |
|---|---|
| `incr.measure.total`, `incr.measure.average`, `incr.measure.daily_average` | the sum of a column; its average over events; the sum per calendar day |
| `incr.measure.min`, `incr.measure.max` | its smallest, its largest value |
| `incr.measure.count`, `incr.measure.occurred`, `incr.measure.distinct` | how many events; whether any, also in order after another step (`after=`); how many different values |
| `incr.measure.latest` | a trait before exposure, such as the plan: for `covariate=` or `by=` |

`days=7` reads the day of exposure and the 6 after it, `band=(21, 28)` days 21 to 27, the second number being the first day left out, as in `incr.measure.total(payments, "amount", band=(21, 28))`, and `pre_days=7` the days before. Every measure but `latest` takes them. `where=` keeps some events: `where=payments.table.amount > 20`. An event with an empty amount refuses the call; `missing="skip"` on the measure leaves out that event and keeps the user, and a note counts such events; `missing="zero"` counts it as 0. No events count as 0; `no_rows="missing"` leaves the user out instead.

**Three days to get right**

- `start` and `end`: users first exposed on these days, both included. A user seen before `start` is left out, and a note counts them.
- `observed_through`: the last day for which the events are complete, usually yesterday. A table that stops earlier counts up to the day before its last event, and a note says so. `"latest_event"` reads every table that way: its last day may be a part of one.
- **Rare events:** an `Events` of refunds alone ends at the last refund, perhaps days before the log does. The days after it do not count as complete, and users whose days end on them are left out (`events_end_early`). Give all measures one `Events` of the whole log and pick the kind on each: `incr.measure.occurred(log, days=7, where=ibis._.kind == "refund")`. How far the log goes is then read from all of it. In a definitions file every fact ends at its own last event: make one fact of the whole log, with the kind among its `properties:`, and pick it with `filters:` in the metric.
- Days are UTC days; `utc_offset=-5` counts them on another clock. A date without a time stays the day it is, and then the whole day of exposure counts as after it.

**A user in two arms** refuses the call; `conflicting="skip"` drops such users and a note counts them.

**Only users who could react.** `trigger=incr.measure.occurred(views)` counts users from the first such event on. The verdict then rests on two checks of the arm sizes, with the planned shares in the design: of all users assigned, and of those the trigger picked. If only the second fails, the treatment changes for whom the trigger fires, and the verdict is `block` (`trigger_mismatch`). Then compare all users, without `trigger=`, or take an event from before anyone can tell the arms apart, such as opening the page and not using what is new on it. That both fit does not prove that the treatment left the trigger alone.

**A funnel.** `after=` on `incr.measure.occurred` names the step before. A step then counts only at or after the moment the user reached the step before, within its own `days=` or `band=` from exposure. Steps may be on different tables, and a step may name any earlier one, as buying after viewing whether or not the user carted. One event can be two steps ("cart or buy", then "buy"): each step filters its own rows. `incr.funnel` gives the share of all users who reached each step, and of each step's users the share that went on:

<details>
<summary>The example: two dataframes of shoppers and their clicks, loaded into DuckDB</summary>

```python
import numpy as np
from datetime import datetime, timedelta

rng = np.random.default_rng(3)
n = 4000
seen = [datetime(2025, 3, 3) + timedelta(minutes=int(m)) for m in rng.integers(0, 1440, n)]
shoppers = pl.DataFrame(
    {"user_id": range(n), "arm": np.where(np.arange(n) % 2, "new", "old"), "seen_at": seen}
)
rows = []
for user, arm, at in shoppers.iter_rows():
    if rng.random() < 0.06:  # some buy without a cart
        rows.append((user, "buy", at + timedelta(hours=rng.uniform(0, 100))))
    if rng.random() < 0.05:  # some carted before the experiment
        rows.append((user, "cart", at - timedelta(hours=5)))
    chances = {"view": 0.5, "cart": 0.44 if arm == "new" else 0.4, "checkout": 0.6, "buy": 0.7}
    for kind, chance in chances.items():
        if rng.random() >= chance:
            break
        at = at + timedelta(hours=rng.uniform(0, 24))
        rows.append((user, kind, at))
clicks = pl.DataFrame(rows, schema=["user_id", "kind", "at"], orient="row")
```

</details>

Then the call:

```python
_ = con.create_table("shoppers", shoppers)
_ = con.create_table("clicks", clicks)
log = incr.measure.Events(con.table("clicks"), time="at")
viewed = incr.measure.occurred(log, days=4, where=ibis._.kind == "view")
carted = incr.measure.occurred(log, days=4, where=ibis._.kind == "cart", after=viewed)
paying = incr.measure.occurred(log, days=4, where=ibis._.kind == "checkout", after=carted)
bought = incr.measure.occurred(log, days=4, where=ibis._.kind == "buy", after=paying)
shop = incr.Exposures(
    con.table("shoppers"),
    unit="user_id",
    arm="arm",
    exposed="seen_at",
    start="2025-03-03",
    end="2025-03-03",
    observed_through="2025-03-06",
    measures={"viewed": viewed, "carted": carted, "paying": paying, "bought": bought},
)
incr.analyze(
    shop,
    control="old",
    design=incr.Randomized(allocation={"old": 0.5, "new": 0.5}),
    metrics=incr.funnel("viewed", "carted", "paying", "bought", role="primary", better="higher"),
)
```
```text
metric         arm  control  treatment  effect   effect_lower  effect_upper  p_value  finding
viewed         new  0.4900   0.4985     0.0173   -0.0446       0.0834        0.604    inconclusive
carted         new  0.1840   0.2235     0.2147   0.0737        0.3750        0.00193  better
paying         new  0.1055   0.1390     0.3175   0.1140        0.5602        0.00122  better
bought         new  0.0775   0.0955     0.2323   0.0062        0.5114        0.0432   better
carted/viewed  new  0.3755   0.4483     0.1940   0.0737        0.3277        0.00107  better
paying/carted  new  0.5734   0.6219     0.0847   -0.0322       0.2157        0.162    inconclusive
bought/paying  new  0.7346   0.6871     -0.0647  -0.1651       0.0477        0.248    inconclusive
effects are lifts, relative to control; 95% intervals
decision: pass
arm sizes: consistent with each unit drawn on its own at these shares
```

Add a guardrail by passing `incr.conversion("carted", name="carted guard", role="guardrail", better="higher", margin_diff=0.02)` to `metrics=`: its row joins the decision.

- `role=` goes to the last share, and the decision rests on it, and on a guardrail where there is one. Here only carting changed: more users carted, so more checked out and bought. The rates after the cart differ by chance.
- A rate between steps describes and does not decide: it moves when other users reach a step, though nothing at that step changed. With 1,000 users an arm, 200 and 400 carting and 100 and 140 buying, buying per user rises from 10% to 14%, while the share of carters who buy falls from 0.50 to 0.35.
- Every step that another follows is a measure of `measures=`; a missing one is refused, with the steps to add. A step the call does not name is read and checked, but has no row.
- A rate of two occurrences, where the first need not come after the second, carries the note `steps_unordered`: a funnel's steps out of the order of their `after=`, or a step with no `after=`.
- The event that exposes or triggers a user is not a step: start with the one after it. An exposure row that is the page view itself, at the same instant, reads 0 for the whole funnel.
- Only `after=` makes steps nest. Over 0/1 columns of a dataframe made by hand, `incr.funnel` checks nothing, and a rate can read above 1.
- A table held in memory (`ibis.memtable`) is refused, and so are tables of two connections: put every dataframe in one connection with `con.create_table`, as above.

**Read once, look several times.** One query can serve the overall reading, segments and days:

```python
summary = incr.summarize(data, plan, by=["country"])
incr.analyze(summary, plan.replace(by="country", metrics=[incr.conversion("paid_later")]))
```
```text
metric      segment  arm  control  effect   effect_lower  effect_upper  p_value  finding
paid_later  eu       new  0.8935   0.0017   -0.0243       0.0284        0.924    inconclusive
paid_later  us       new  0.8951   -0.0050  -0.0418       0.0331        0.815    inconclusive
effects are lifts, relative to control; 95% intervals
```

**Day by day** needs no more than `trend="cumulative"` in the call; the exposures know the days ([what the rows mean](days.md)).

**Save the users, and read them again.** One row per user, with what the plan needs; `keep=` adds columns for a later `by=`:

```python
data.units(plan, keep=["country"]).to_parquet(
    "units.parquet"
)  # or con.create_table("checkout_units", ...)
saved = pl.read_parquet("units.parquet")
incr.analyze(saved, plan, arm="arm", unit="user_id")  # the same answer, without the events
```
```text
metric      arm  control  treatment  effect   effect_lower  effect_upper  p_value   finding
spend       new  52.6350  59.9330    0.1242   0.0896        0.1598        2.33e-13  higher
paid_later  new  0.8940   0.8935     -0.0006  -0.0218       0.0211        0.982     inconclusive
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

A user whose days are not over is empty in that table, not zero. If there are any, give the metric `missing="skip"`, never `"zero"`; `"skip"` is what the warehouse does by itself. Written into the plan, `arm="arm"` and `missing="skip"` let the one plan read both.

`incr.warehouse.sql(data, plan)` is the query as text.

**Looks.** A plan with `sequential=` is read from the log as it fills; each later call gets the look before it:

```python
from dataclasses import replace

looks = plan.replace(
    design=incr.Randomized(allocation={"old": 0.5, "new": 0.5}),
    sequential=incr.Sequential(method="asymptotic", expected_units=4000),
)
first = incr.analyze(replace(data, observed_through="2025-03-11"), looks)
incr.analyze(data, previous=first)  # later: the same log, three days further
```
```text
metric      arm  effect   effect_lower  effect_upper  finding
spend       new  0.1242   0.0712        0.1799        higher
paid_later  new  -0.0006  -0.0331       0.0331        inconclusive
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
arm sizes: consistent with each unit drawn on its own at these shares
```

**Definitions in files.** Tables, metrics and experiments can live in YAML: `definitions = incr.warehouse.load("definitions/", con)`, then `incr.analyze(definitions.exposures("checkout"), definitions.spec("checkout"))`. A mistake is refused at `load`, with its place. A metric's `window_days: 7` is `days=7`, and `window_days: [21, 28]` is `band=(21, 28)`; for a conversion from a later day, write `type: retention` with `threshold_days:`; a ratio's numerator and denominator may each have their own, and need a window both or neither. An experiment's `breakouts:` are checked and named when you print `definitions`, but no call reads them unasked: `incr.analyze(..., by="country")`, one at a time. A metric's `description:` is shown on the dashboard when a reader clicks it. An experiment's goes under the title: `incr.dashboard.show(..., description=definitions.description("checkout"))`.

A whole file, with one metric:

```python
from pathlib import Path

Path("plain").mkdir()
_ = Path("plain/checkout.yaml").write_text("""
fact_sources:
  - name: payments
    sql: SELECT *, 'paid' AS event FROM payments
    timestamp_column: paid_at
    entities: [user_id]
    facts: [{name: paid, column: amount}]
exposures:
  - {name: seen, sql: "SELECT user_id AS unit_id, seen_at AS ts, arm AS group_id FROM exposures"}
metrics:
  - {name: spend, type: mean, entity: user_id, fact: paid, aggregation: sum, window_days: 7, preferred_direction: increase}
experiments:
  - name: checkout
    exposure: seen
    unit: user_id
    start: 2025-03-03
    end: 2025-03-07
    observation_end: 2025-03-14
    control_group: old
    allocation: {old: 0.5, new: 0.5}
    plan: {primary: spend}
""")
plain = incr.warehouse.load("plain", con)
incr.analyze(plain.exposures("checkout"), plain.spec("checkout"))
```
```text
metric  arm  control  treatment  effect  effect_lower  effect_upper  p_value   finding
spend   new  52.6350  59.9330    0.1387  0.1016        0.1770        1.79e-14  better
effects are lifts, relative to control; 95% intervals
decision: pass
arm sizes: consistent with each unit drawn on its own at these shares
```

Such files take no funnel yet: read one from an `incr.Exposures` in code, as in the funnel example above.

**Which warehouses.** DuckDB and PostgreSQL are tested with every change. Snowflake and BigQuery are tested before a release, by fewer tests: each kind of measure, means, ratios, conversions, covariates, segments, clusters, looks, days since exposure, switchbacks, definitions in files and saved results have to give what the same data give as a dataframe. Other warehouses that Ibis reaches are not tested.

Increment sends queries that only read; for SQL in definition files, PostgreSQL makes a temporary view and drops it. That SQL is refused if it would change anything, but it can read whatever your connection may read, so a file from someone you do not trust needs a connection that may read little.

## Metrics shared with other tools

Metrics that a report also reads can stay in one file of the format [`increment-metrics`](https://github.com/kylejcaron/increment/tree/main/packages/metric-definitions). A `metric_definitions:` block beside the other sections takes some of them, by name. It needs `pip install "increment[metric-definitions]"`.

```python
from pathlib import Path

Path("definitions").mkdir()
_ = Path("definitions/shop.metrics.yaml").write_text("""
version: 1
sources:
  payments: {table: payments, row_key: payment_id, entities: {user: user_id}, time: paid_at}
measures:
  revenue: {source: payments, sum: amount}
  payment_count: {source: payments, count_rows: true}
metrics:
  revenue_per_payment: {formula: revenue / payment_count}
""")
_ = Path("definitions/checkout.yaml").write_text("""
metric_definitions:
  file: shop.metrics.yaml  # in this folder, or one below it
  use: [revenue_per_payment]
  sources: {payments: payments}  # a source there: a fact source here
  measures: {revenue: paid, payment_count: paid}  # a sum or count there: a fact here
  metrics:
    revenue_per_payment: {entity: user, window_days: 7, preferred_direction: increase}
fact_sources:
  - name: payments
    sql: SELECT *, 'paid' AS event FROM payments
    timestamp_column: paid_at
    entities: [user_id]
    facts: [{name: paid, column: amount}]
exposures:
  - {name: seen, sql: "SELECT user_id AS unit_id, seen_at AS ts, arm AS group_id FROM exposures"}
experiments:
  - name: checkout
    exposure: seen
    unit: user_id
    start: 2025-03-03
    end: 2025-03-07
    observation_end: 2025-03-14
    control_group: old
    allocation: {old: 0.5, new: 0.5}
    plan: {primary: revenue_per_payment}
""")
definitions = incr.warehouse.load("definitions", con)
incr.analyze(definitions.exposures("checkout"), definitions.spec("checkout"))
```
```text
metric               arm  control  treatment  effect  effect_lower  effect_upper  p_value   finding
revenue_per_payment  new  26.9854  30.7428    0.1392  0.1095        0.1698        7.32e-22  better
effects are lifts, relative to control; 95% intervals
decision: pass
arm sizes: consistent with each unit drawn on its own at these shares
```

- **What can be taken:** a ratio of two named sums or row counts, a `per_unit_mean` and a `conversion`, over `window_days:` days from the day of entry. A window from a later day is written under `metrics:`. Any other formula, and a filter on a joined table or on a date, is refused, with what to write instead.
- **What is checked:** the file says that `row_key` names each row once. If one repeats or is empty, or a payment has no user or no time, there is no result. That holds for every row of the fact, also of people outside the experiment.
- **A population** (for `per_unit_mean` and `conversion`) must hold exactly the users enrolled, each once, and the experiment can have no `trigger:`. A metric written under `metrics:` needs no such table: it counts every user enrolled.

## Margins in a definitions file

A guardrail in a definitions file takes one margin, under `plan: guardrails:`:

```yaml
plan:
  guardrails:
    - {metric: refunds, margin: 0.05}               # a lift: 5% of the control's value
    - {metric: balance, margin_abs: 0.5}            # a difference, in the metric's own units
```

- `margin:` is relative. The guardrail passes only when the metric is shown to lose less than that share of the control. `margin: 0.005` is half a percent.
- `margin_abs:` is in the metric's units. `margin_abs: 0.005` is half a point on a rate of 0 to 1. Use it for a metric that can be zero or below, such as a balance.

The key `margin_diff:` is refused: the file takes `margin_abs:`. Give one of the two per guardrail.

## What is fetched

| Only totals, whatever the number of users | A row per user, to the memory of your machine |
|---|---|
| means, conversions and ratios, also with a cap, `by=`, `cluster=` or a prior | `incr.quantile` and `incr.custom` |
| one number as covariate, a gap filled with `"mean"` or `"zero"` | several covariates, a category, or `covariate_missing="indicator"` |
| `incr.Encouragement` | looks (`sequential=`), `incr.Observational` with adjustment or clusters, and a table with a row per user and day (`date=`) |

- **How much.** With three million users in DuckDB a median took 0.4 GB of memory, a mean with two covariates 1.9 GB, a mean with one covariate no more than any total. With 14 million users and twelve covariates it was 15 GB and 14 seconds.
- **Whole clusters.** With `cluster=`, a covariate, one or several, fetches a row per cluster, not per user; a summary keeps those rows.
- **One such metric makes the whole call fetch.** The row then holds the columns of every metric in the call. Ask for it in a call of its own; metrics that are judged together need one call.
- **To stay with totals,** use one covariate, such as a model's prediction made from the others, or a conversion over a limit in place of a percentile.
- Read from an `incr.Exposures`, a baseline holds its whole weeks too, of the users who entered from `start` to `end`: give the log from the first day users could enter.
- [Sizing](planning.md) from a warehouse fetches at most 100,000 users; beyond that it asks for totals, but for a percentile, several covariates, clusters and uptake.
