# Switchbacks: stores that take turns

Use one when users of the same place affect each other. A window is one period of one store; the effect is the average window's total under treatment less that under control.

| Law | Each store runs | When |
|---|---|---|
| `incr.switchback.Paired(shared=False, washout=1, observe=3)` | pairs of periods, one of each arm, in random order | the usual choice with several stores |
| `incr.switchback.FixedCount(periods=5, treated={"treatment": 2}, shared=False, washout=1, observe=3)` | cycles of five periods, two treated | more arms, or unequal shares |
| `incr.switchback.Coin(probability=0.5, shared=False, washout=1, observe=3)` | a coin per window | one or few stores and many windows |

`shared=True` gives every store the same schedule: when stores affect each other, too. `washout` steps after a switch are thrown away: make them at least as long as the last arm can still act. **That is an assumption, and nothing in the result can check it.**

Three more options of every law: `carryover=` drops further steps of the kept ones, `burnout=` the last steps of a period, and `Paired(treatment="new")` names its treatment arm, as the keys of `treated=` do.

**From timestamps.** Give the law a calendar, and pass the events:

```python
from datetime import UTC, datetime

law = incr.switchback.Paired(
    shared=False,
    washout=1,
    observe=3,
    first_step=datetime(2025, 3, 1, tzinfo=UTC),
    step_length=timedelta(hours=1),
)
schedule = incr.switchback.draw(
    law,
    units=[f"store-{k}" for k in range(1, 13)],
    cycles=20,
    seed=7,
    control="control",
    unit="store",
    time="at",
)
events = pl.DataFrame(
    {
        "store": rng.choice([f"store-{k}" for k in range(1, 13)], 60_000),
        "at": pl.Series(
            datetime(2025, 3, 1) + timedelta(hours=1) * h for h in rng.random(60_000) * 160
        ).dt.replace_time_zone("UTC"),
        "orders": 1,
    }
)
incr.analyze(events, design=schedule, metrics=[incr.mean("orders", missing="zero")])
```
```text
metric  arm        control  effect  effect_lower  effect_upper  p_value  finding
orders  treatment  93.3792  0.7250  -1.0069       2.4345        0.375    inconclusive
effects are differences, in the metric's units; 95% intervals
```

`missing="zero"` says that an hour without events had none. It works for a ratio too: such an hour adds nothing to either column, as a table with a row of zeros for that hour would. A schedule you did not draw here: `incr.switchback.Schedule(law, log, control="control", units=stores, cycles=20)`, where `log` has a row with the arm of each store, cycle and period; the log and the stores may be tables of a warehouse, and stores may go by whole numbers. `incr.switchback.check(events, design=schedule)` shows what the schedule realised before you read an outcome.

**From a warehouse, with one row per order.** Orders with their own time go in as they are, as above: pass the table with the same `schedule`. If your log numbers the steps instead, add its rows up in a view first, one row per step:

```python
import ibis

numbered = incr.switchback.draw(
    incr.switchback.Paired(shared=False, washout=1, observe=3),
    units=[f"store-{k}" for k in range(1, 13)],
    cycles=20,
    seed=7,
    control="control",
    unit="store",
)
hour = (pl.col("at") - datetime(2025, 3, 1, tzinfo=UTC)).dt.total_hours()
order_log = events.select(
    "store", "orders", cycle=hour // 8, period=hour % 8 // 4, step=hour % 4
).join(numbered.to_frame("polars"), on=["store", "cycle", "period"])

con = ibis.duckdb.connect()
_ = con.create_table("order_log", order_log)
_ = con.raw_sql("""
CREATE VIEW steps AS SELECT store, cycle, period, step, arm, SUM(orders) AS orders
FROM order_log GROUP BY store, cycle, period, step, arm
""")
incr.analyze(con.table("steps"), design=numbered, metrics=[incr.mean("orders", missing="zero")])
```
```text
metric  arm        control  effect  effect_lower  effect_upper  p_value  finding
orders  treatment  93.3792  0.7250  -1.0069       2.4345        0.375    inconclusive
effects are differences, in the metric's units; 95% intervals
```

Use `MAX` in place of `SUM` for a conversion of 0 and 1. SQL leaves an empty value out of both, so an order without an amount counts as nothing there. The log itself is refused, with the number of steps that have several rows: nothing tells an order from a row that was copied.

**How many stores, or how many weeks?** Fix one, and the other is found:

```python
pilot = incr.Baseline.from_data(events, incr.mean("orders", missing="zero"), design=schedule)
incr.sample_size(pilot, diff=2.0, cycles=20)  # how many stores, at 20 cycles each
incr.sample_size(pilot, lift=0.02, units=12)  # how many cycles, with these 12 stores
```
```text
SwitchbackPlan(units=17, cycles=20 (6.667 days), diff=2, power=0.822, alpha=0.05,
               alternative='two-sided', unusable=6.899e-07, lift=0.02142 (+2.142%), pilot_units=12)
SwitchbackPlan(units=12, cycles=48 (16 days), diff=1.868, power=0.804, alpha=0.05,
               alternative='two-sided', unusable=6.507e-07, lift=0.02 (+2%), pilot_units=12)
```

`unusable` is the chance that a drawn schedule cannot be analysed (`incr.switchback.unusable_chance` gives it for any size); `draw` never returns such a one. Without a pilot, type one:

| Law | Baseline | From |
|---|---|---|
| pairs | `incr.switchback.Baseline.orders(law, 4.0, cycles=20)` | how much treated less control varies between stores when nothing is done |
| a coin | `incr.switchback.Baseline.windows(law, 2.0)` | the standard deviation of a store's windows |
| a coin | `incr.switchback.Baseline.from_history(law, rows, cycles=24)` | past windows without treatment, a list per store |
| pairs or a fixed count, for a conversion | `incr.switchback.Baseline.conversion(law, 0.1)` | the share of periods with one |

**Few stores.** A mean or a conversion from pairs or a fixed count is tested over the schedules the design could have drawn, and by Student's t: an effect is ruled out only where both rule it out. With eight stores of one cycle 96% of the 95% intervals hold the truth. Four stores of one cycle have 16 schedules, too few for a 95% interval: the row has its effect and its p-value, and says `too_few_schedules`. Six are enough when both orders are equally likely. (A draw is one cycle of one store, or one cycle of a shared schedule.) With `probability=0.8` one schedule can be so likely that it leaves nothing to rule out, and more stores are needed. A ratio, a mean adjusted by a forecast, and a design of more than 1,000 draws rest on Student's t alone ([how far](../limitations.md)).

**Rare events under an uneven coin.** With a coin at 0.2 and an event in 1 of 20 windows (20 stores, 20 windows each), 92% of the 95% intervals held the truth, and the misses were nearly all on one side: 7.9% said "lower" and 0.4% "higher", where 2.5% each was promised. The result then carries the note `few_events`, when fewer than 10 windows of the rarer arm have an event, or fewer than 10 have none. Values that are mostly zero (92%) or strongly skewed (94%) miss the same way, and no note says so. A coin at 0.5 has no such problem.

**A plan promises too much**

- from a small pilot of pairs: with 4 stores and 6 cycles it said 0.82 and the true power was 0.67 on average; with 12 stores 0.75, with 20 stores 0.79. Below 10 stores the plan carries the note `small_pilot`, which says how far off the size can be;
- for a coin when a store has few windows: with 20 windows, 30% treated, 0.815 was claimed and 0.754 found; the plan then carries the note `few_windows`;
- for six stores of one cycle or fewer, where p-values come in large steps: with six it said 0.69 and had 0.60, with eight 0.92 and 0.91. No note says so;
- for values that are mostly zero under uneven shares: with 90% zeros and 4 of 5 periods treated it claimed 0.86 and had 0.77. No note says so.

A forecast made before the first assignment can be a covariate of a mean; its table needs the columns `forecast_at` and `assigned_at`, which are checked. There is no `by=`, no looks, no secondary, and no margin as a lift. Only a coin's arm sizes can be checked, so with the other laws no decision reads `pass`.
