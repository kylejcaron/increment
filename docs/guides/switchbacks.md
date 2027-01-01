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
orders  treatment  93.3792  0.7250  -1.0023       2.4608        0.376    inconclusive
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
orders  treatment  93.3792  0.7250  -1.0023       2.4608        0.376    inconclusive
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

<<<<<<< HEAD
`unusable` is the chance that a drawn schedule cannot be analysed (`incr.switchback.unusable_chance` gives it for any size); `draw` never returns such a one. A plan does not read a forecast: a pilot of a forecast-adjusted mean is refused, and a spec that names one is sized as the plain mean, so the plan counts neither what the forecast removes from the noise nor what its own test costs. Without a pilot, type one:
=======
Never ran one? Draw a schedule over past weeks when nothing was treated, and read the pilot from those orders with it. Here `events` stands for them:

```python
stores = [f"store-{k}" for k in range(1, 13)]
pretend = incr.switchback.draw(
    law, units=stores, cycles=20, seed=11, control="control", unit="store", time="at"
)
incr.Baseline.from_data(events, incr.mean("orders", missing="zero"), design=pretend)
```
```text
Baseline(paired orders of 'orders': control averages 93.95, treated less control varies by 2.575 (sd) between units of 20 cycles)
```

`unusable` is the chance that a drawn schedule cannot be analysed (`incr.switchback.unusable_chance` gives it for any size); `draw` never returns such a one, and a plan for a size where it would refuse nearly every one carries the note `unsupported_schedule`. Without a pilot, type one:
>>>>>>> join-polish

| Law | Baseline | From |
|---|---|---|
| pairs | `incr.switchback.Baseline.orders(law, 4.0, cycles=20)` | how much treated less control varies between stores when nothing is done |
| a coin | `incr.switchback.Baseline.windows(law, 2.0)` | the standard deviation of a store's windows |
| a coin | `incr.switchback.Baseline.from_history(law, rows, cycles=24)` | past windows without treatment, a list per store |
| pairs or a fixed count, for a conversion | `incr.switchback.Baseline.conversion(law, 0.1)` | the share of periods with one |

**Few stores.** A switchback's p-value and interval come from the schedules its law could have drawn. With four stores of one cycle there are 16, and none rules out an effect at 95%: the row says `too_few_schedules`, and its columns `next_units` and `next_cycles`, and its note, say how many would do. Drawn at 0.8, the schedule may be so likely that nothing is ruled out either (`common_schedule`); the note then says to draw at 0.5. A forecast-adjusted mean is tested the same way: with 8 stores of one cycle drawn at 0.8 its interval held the truth in 98.5% of runs where Student's t alone held it in 93.3%, and a guardrail whose margin was the true effect passed in 1.8% where the t passed it in 9.8%. Ratios are still tested by Student's t, and the note under the result names them. Where the law cannot reach the level, a ratio row shows its estimate alone, with no p-value and no interval, because the t could read a p-value no schedule of the law can give. A p-value from drawn schedules comes with its standard error, `p_se`; when the level lies within twice that of the p-value, the note `draws_near_level` says to treat the row as borderline. Coins are tested by Student's t too.

A p-value below 0.05 can still stand beside an interval that holds 0: the effects not ruled out need not be one stretch, and the interval runs to the outermost of them. The row then finds no direction, and the note `direction_not_settled` says so. Where there are more than 4,096 schedules, 9,999 are drawn from a fixed start and given to the stores in the order of their names, so renaming stores moves a p-value a little, within its `p_se`.

```python
log = pl.DataFrame(
    {
        "store": ["north", "north", "south", "south", "east", "east", "west", "west"],
        "cycle": 0,
        "period": [0, 1] * 4,
        "arm": ["control", "treatment", "treatment", "control"] * 2,
    }
)
four = incr.switchback.Schedule(
    incr.switchback.Paired(shared=False, washout=0, observe=1),
    log,
    control="control",
    units=["north", "south", "east", "west"],
    cycles=1,
    unit="store",
)
measured = log.with_columns(step=0, orders=pl.Series([31, 36, 41, 35, 28, 33, 46, 40]))
incr.analyze(measured, design=four, metrics=[incr.mean("orders")])
```
```text
metric  arm        control  effect  effect_lower  effect_upper  confidence  p_value  finding       reason
orders  treatment  33.5000  5.5000  null          null          null        0.125    inconclusive  too_few_schedules
effects are differences, in the metric's units
too_few_schedules: this size leaves too few other schedules for a test to reach this level
note: treatment: to get an interval for orders, run 2 cycles for each unit next time
```

**Rare events under uneven shares.** With a coin at 0.2 and an event in 1 of 20 windows (20 stores, 20 windows each), 92% of the 95% intervals held the truth, and the misses were nearly all on one side: 7.9% said "lower" and 0.4% "higher", where 2.5% each was promised. A fixed count does the same: with the arm in 1 of 4 periods, 6 stores of 6 cycles and 2% against 3%, 94.2% held the truth, and a guardrail whose margin was the true effect passed in 26.0% of runs, where 5% was promised. The result then carries the note `few_events`, when the arm with under two thirds of the other's windows has fewer than 10 with an event, or fewer than 10 with none. Values that are mostly zero (92%) or strongly skewed (94%) miss the same way, and no note says so. A coin at 0.5 has no such problem, and it mends two more cases of a coin:
- where the rarer arm's events rise from 2% of windows to 5%, intervals held the truth in 73.6% (8 stores of 12 windows) to 91.0% (20 of 20) at 0.2, and in 83.9 to 92.2% at 0.3. Run the coin at 0.5, where 93.6 to 96.5% did;
- skewed values under a coin at 0.2 held it in 90.6% (4 stores of 40 windows) to 94.8%. Run the coin at 0.5 (95.2 to 98.4%).

**A plan promises too much**

- from a small pilot of pairs: with 4 stores and 6 cycles it said 0.82 and the true power was 0.67 on average; with 12 stores 0.75, with 20 stores 0.79. Below 10 stores the plan carries the note `small_pilot`, which says how far off the size can be;
- for a coin when a store has few windows: with 20 windows, 30% treated, 0.815 was claimed and 0.754 found; the plan then carries the note `few_windows`;
- for values that are mostly zero under uneven shares: with 90% zeros and 4 of 5 periods treated it claimed 0.86 to 0.89 and had 0.80. No note says so.
- for pairs drawn at 0.5 up to 8 stores times cycles or with fewer than 6 stores, an order other than 0.5 at every size, a shared schedule below 20 blocks, a fixed count of one arm below 20 stores, or of several arms at every size, and for a conversion where each arm expects fewer than 10 windows with an event, or fewer than 10 without one, at the effect planned, the formula's power was measured away from the test's; such a plan carries the note `power_off_test`:

Found is the share of simulated experiments whose row, which asks the schedules and Student's t together, has a p-value below 0.05; 1,000 experiments each.

| Design | Planned | Found |
|---|---|---|
| own orders at 0.8: 4 / 8 / 20 stores, 6 cycles | 0.13 / 0.27 / 0.65 | 0.19 / 0.31 / 0.66 |
| shared order at 0.5: 6 / 12 / 20 cycles | 0.19 / 0.55 / 0.80 | 0.10 / 0.48 / 0.78 |
| shared order at 0.8: 6 / 12 / 20 cycles | 0.29 / 0.71 / 0.94 | 0.00 / 0.47 / 0.86 |
| a fixed count of one arm, own orders: 4 / 8 / 20 stores, 6 cycles | 0.10 / 0.18 / 0.44 | 0.10 / 0.16 / 0.43 |
| pairs at 0.5, a conversion of 20% raised to 80%: 10 stores × 1 cycle | 0.84 | 0.56 |
| pairs at 0.5, a conversion of 1% raised to 11%: 12 stores × 4 cycles | 0.49 | 0.29 |

Where every schedule is as likely as any other (pairs drawn at 0.5, fixed counts), p-values come in steps: six stores of one cycle have 64 schedules, so a 5% test runs at 2/64, and the plan is made at that level. It can still promise too much with very few draws. Found for plans of 60% power:

| Design | Found |
|---|---|
| pairs at 0.5: 4 stores × 2 / 3 / 4 cycles | 0.52 / 0.56 / 0.60 |
| pairs at 0.5: 5 × 2 / **6 × 1** / 8 × 1 / 8 × 4 | 0.57 / **0.49** / 0.56 / 0.60 |
| pairs at 0.8: 4 × 2 / **6 × 1** / 8 × 1 | **0.41** / **0.25** / 0.52 |
| a fixed count, 1 of 3 periods: 5 × 2 / 20 × 2; 2 of 4: 8 × 2 | 0.60 / 0.61; 0.60 |
| a fixed count of two arms, 1 of 3 periods each: 6 × 3 | 0.56 |
| shared order at 0.5: 7 / 20 cycles; at 0.8: 12 | 0.57 / 0.61; 0.70 |
| a shared fixed count, 1 of 3 periods: 8 cycles | 0.59 |

A size too small for any schedule to reach the level has power 0.

A forecast made before the first assignment can be a covariate of a mean; its table needs the columns `forecast_at` and `assigned_at`, which are checked. Do not train it on the experiment's own periods, or change it once they have begun: it then holds part of the effect and hides it, and the two dates cannot show that. A forecast that took 30% of its value from the period's own outcome made a true effect of 1.00 read 0.64. There is no `by=`, no looks, no secondary, and no margin as a lift. Only a coin's arm sizes can be checked, so with the other laws no decision reads `pass`.
