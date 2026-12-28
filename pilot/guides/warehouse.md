# From a warehouse

You name the table that says who saw what, and the events that say what followed. `incr` sends one query and writes nothing. For most metrics only totals come back; [some fetch a row per user](#what-is-fetched).

<details>
<summary>The example: an <code>exposures</code> and a <code>payments</code> table in DuckDB</summary>

```python
import ibis

con = ibis.duckdb.connect()
_ = con.raw_sql("""
CREATE TABLE exposures AS SELECT i AS user_id, CASE WHEN i % 2 = 0 THEN 'old' ELSE 'new' END AS arm,
  CASE WHEN i % 3 = 0 THEN 'us' ELSE 'eu' END AS country,
  TIMESTAMP '2025-03-03' + INTERVAL 1 MINUTE * (i * 7 % 7200) AS seen_at FROM range(4000) t(i);
CREATE TABLE payments AS SELECT i % 4000 AS user_id, 5.0 + i % 4000 % 40 + i % 7 AS amount,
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
metric      arm  control  treatment  effect   effect_lower  effect_upper  scale  confidence  p_value   finding       reason
spend       new  52.6350  59.9330    0.1242   0.0896        0.1598        lift   0.95        2.33e-13  higher        null
paid_later  new  0.8940   0.8935     -0.0006  -0.0218       0.0211        lift   0.95        0.982     inconclusive  null
```

| Measure | A user's value |
|---|---|
| `incr.measure.total`, `incr.measure.average`, `incr.measure.daily_average` | the sum of a column; its average over events; the sum per calendar day |
| `incr.measure.min`, `incr.measure.max` | its smallest, its largest value |
| `incr.measure.count`, `incr.measure.occurred`, `incr.measure.distinct` | how many events; whether any, also in a `band=` of days; how many different values |
| `incr.measure.latest` | a trait before exposure, such as the plan: for `covariate=` or `by=` |

`days=7` reads the day of exposure and the 6 after it, `pre_days=7` the days before. `where=` keeps some events: `where=payments.table.amount > 20`. An event with an empty amount refuses the call; `missing="skip"` on the measure leaves out that event and keeps the user, and a note counts such events; `missing="zero"` counts it as 0. No events count as 0; `no_rows="missing"` leaves the user out instead.

**Three days to get right**

- `start` and `end`: users first exposed on these days, both included. A user seen before `start` is left out, and a note counts them.
- `observed_through`: the last day for which the events are complete, usually yesterday. A table that stops earlier counts up to the day before its last event, and a note says so. `"latest_event"` reads every table that way: its last day may be a part of one.
- Days are UTC days; `utc_offset=-5` counts them on another clock. A date without a time stays the day it is, and then the whole day of exposure counts as after it.

**A user in two arms** refuses the call; `conflicting="skip"` drops such users and a note counts them. **Only users who could react:** `trigger=incr.measure.occurred(views)` counts users from the first such event on.

**Read once, look several times.** One query can serve the overall reading, segments and days:

```python
summary = incr.summarize(data, plan, by=["country"])
incr.analyze(summary, plan.replace(by="country", metrics=[incr.conversion("paid_later")]))
```
```text
metric      segment  arm  control  effect   effect_lower  effect_upper  scale  confidence  p_value  finding       reason
paid_later  eu       new  0.8935   0.0017   -0.0243       0.0284        lift   0.95        0.924    inconclusive  null
paid_later  us       new  0.8951   -0.0050  -0.0418       0.0331        lift   0.95        0.815    inconclusive  null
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
metric      arm  control  treatment  effect   effect_lower  effect_upper  scale  confidence  p_value   finding       reason
spend       new  52.6350  59.9330    0.1242   0.0896        0.1598        lift   0.95        2.33e-13  higher        null
paid_later  new  0.8940   0.8935     -0.0006  -0.0218       0.0211        lift   0.95        0.982     inconclusive  null
```

A user whose days are not over is empty in that table, not zero. If there are any, give the metric `missing="skip"`, never `"zero"`; `"skip"` is what the warehouse does by itself. Written into the plan, `arm="arm"` and `missing="skip"` let the one plan read both.

`incr.warehouse.sql(data, plan)` is the query as text.

**Definitions in files.** Tables, metrics and experiments can live in YAML: `definitions = incr.warehouse.load("definitions/", con)`, then `incr.analyze(definitions.exposures("checkout"), definitions.spec("checkout"))`. A mistake is refused at `load`, with its place.

DuckDB and PostgreSQL are tested. For Snowflake and BigQuery the query was written out and never run. `incr` sends queries that only read; for SQL in definition files, PostgreSQL makes a temporary view and drops it. That SQL is refused if it would change anything, but it can read whatever your connection may read, so a file from someone you do not trust needs a connection that may read little.

## What is fetched

| Only totals, whatever the number of users | A row per user, to the memory of your machine |
|---|---|
| means, conversions and ratios, also with a cap, `by=`, `cluster=` or a prior | `incr.quantile` and `incr.custom` |
| one number as covariate, a gap filled with `"mean"` or `"zero"` | several covariates, a category, or `covariate_missing="indicator"` |
| `incr.Encouragement` | looks (`sequential=`), `incr.Observational` with adjustment or clusters, and a table with a row per user and day (`date=`) |

- **How much.** With three million users in DuckDB a median took 0.4 GB of memory, a mean with two covariates 1.9 GB, a mean with one covariate no more than any total. With 14 million users and twelve covariates it was 15 GB and 14 seconds.
- **One such metric makes the whole call fetch.** The row then holds the columns of every metric in the call. Ask for it in a call of its own; metrics that are judged together need one call.
- **To stay with totals,** use one covariate, such as a model's prediction made from the others, or a conversion over a limit in place of a percentile.
- [Sizing](planning.md) from a warehouse fetches at most 100,000 users; beyond that it asks for totals, but for a percentile, several covariates, clusters and uptake.
