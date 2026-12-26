# From a warehouse

You name the table that says who saw what, and the events that say what followed. `incr` sends one query and writes nothing.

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
    con.table("exposures"), unit="user_id", arm="arm", exposed="seen_at",
    start="2025-03-03", end="2025-03-07", observed_through="2025-03-14",
    measures={
        "spend": incr.measure.total(payments, "amount", days=7),
        "spend_before": incr.measure.total(payments, "amount", pre_days=7),
        "paid_later": incr.measure.occurred(payments, band=(3, 7)),
    },
)
plan = incr.Spec(control="old", metrics=[
    incr.mean("spend", covariate="spend_before"), incr.conversion("paid_later"),
])
incr.analyze(data, plan)
```
```text
metric      arm  control  treatment  effect   effect_lower  effect_upper  scale  confidence  p_value   finding       reason
spend       new  52.6350  59.9330    0.1242   0.0896        0.1598        lift   0.95        2.33e-13  higher        null
paid_later  new  0.8940   0.8935     -0.0006  -0.0270       0.0243        lift   0.95        0.982     inconclusive  null
```

| Measure | A user's value |
|---|---|
| `incr.measure.total`, `incr.measure.average`, `incr.measure.daily_average` | the sum of a column; its average over events; the sum per calendar day |
| `incr.measure.min`, `incr.measure.max` | its smallest, its largest value |
| `incr.measure.count`, `incr.measure.occurred`, `incr.measure.distinct` | how many events; whether any, also in a `band=` of days; how many different values |
| `incr.measure.latest` | a trait before exposure, such as the plan: for `covariate=` or `by=` |

`days=7` reads the day of exposure and the 6 after it, `pre_days=7` the days before. `where=` keeps some events: `where=payments.table.amount > 20`. No events count as 0; `no_rows="missing"` leaves the user out instead.

**Three days to get right**

- `start` and `end`: users first exposed on these days, both included.
- `observed_through`: the last day for which the events are complete, usually yesterday. Too late a day counts missing events as zeros. `"latest_event"` reads it from the tables.
- Days are UTC days; `utc_offset=-5` counts them on another clock.

**A user in two arms** refuses the call; `conflicting="leave_out"` drops such users and a note counts them. **Only users who could react:** `trigger=incr.measure.occurred(views)` counts users from the first such event on.

**Read once, look several times.** One query can serve the overall reading, segments and days:

```python
summary = incr.summarize(data, plan, by=["country"])
incr.analyze(summary, plan.replace(by="country", metrics=[incr.conversion("paid_later")]))
```
```text
metric      segment  arm  control  effect   effect_lower  effect_upper  scale  confidence  p_value  finding       reason
paid_later  eu       new  0.8935   0.0017   -0.0321       0.0333        lift   0.95        0.936    inconclusive  null
paid_later  us       new  0.8951   -0.0050  -0.0580       0.0425        lift   0.95        0.856    inconclusive  null
```

**Day by day** needs no more than `trend="cumulative"` in the call; the exposures know the days ([what the rows mean](days.md)).

`incr.warehouse.sql(data, plan)` is the query as text. `data.units(keep=["country"])` is a table with one row per user, to inspect or to save; `keep=` names the columns a later `by=` needs. In it, a user whose days are not over has an empty value: analyse it with `missing="skip"`.

**Definitions in files.** Tables, metrics and experiments can live in YAML: `definitions = incr.warehouse.load("definitions/", con)`, then `incr.analyze(definitions.exposures("checkout"), definitions.spec("checkout"))`. A mistake is refused at `load`, with its place.

Only DuckDB was run in the tests; the others rest on Ibis.
