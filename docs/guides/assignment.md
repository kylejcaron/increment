# Assignment: which arm, and how much traffic

The same user always gets the same answer, here and in the JavaScript SDK. Shares are basis points: 10,000 is everybody.

In Node, at the edge or in a browser, see [assignment in JavaScript](assign-experiments.md). That page also says what to save and how to measure a holdout.

```python
compiled = incr.assignment.compile(
    {
        "protocol": 1,
        "revision": "2025-03-01",
        "experiments": [
            {
                "key": "cart",
                "enrollment_bps": 3000,
                "arms": [
                    {"key": "control", "weight_bps": 5000},
                    {"key": "treatment", "weight_bps": 5000},
                ],
            }
        ],
        "layers": [
            {
                "key": "checkout",
                "ranges": [{"experiment": "cart", "start_bps": 6000, "end_bps": 10000}],
            }
        ],
        "holdouts": [{"key": "shopping", "held_out_bps": 1000, "targets": ["checkout"]}],
    }
)
users = ["user-0", "user-6", "user-8", "user-9"]
for user, found in zip(users, compiled.assign_all("checkout", users)):
    print(user, found.status, found.arm)

compiled.assign("checkout", "user-6").arm
compiled.holdout("shopping", "user-9").group
```
```text
user-0 unallocated None
user-6 assigned treatment
user-8 not_enrolled None
user-9 held_out None
'treatment'
'held_out'
```

Serve the usual product unless `status` is `assigned`. Experiments of one layer never share a user; a holdout keeps its users out of all its targets. Raising only `enrollment_bps` keeps everyone who was already in.

**A bandit's weights.** Pass a table with a row for each unit so far; the weights are ready to be an experiment's `arms`.

```python
import increment as incr
import polars as pl

tasks = pl.DataFrame(
    {
        "task_id": range(40),
        "model": ["haiku", "opus"] * 20,
        "cost": [0.2, 8.5, 0.3, 9.5] * 10,
        "clean": [1, 1] * 19 + [0, 1],
    }
)
weights = incr.assignment.bandit_weights(
    tasks,
    arm="model",
    unit="task_id",
    metrics=[incr.mean("cost"), incr.conversion("clean")],
    minimize="cost",
    require={"clean": {"at_least": 0.90}},
)
weights.arms
weights.units
```
```text
[{'key': 'haiku', 'weight_bps': 8212}, {'key': 'opus', 'weight_bps': 1788}]
40
```

The table is a dataframe, a table in a warehouse or a saved `Summary`, and the keywords are those of `incr.summarize`; a bandit compares no arm with another, so it needs no control, and `incr.summarize` needs none either. The goal and the bar are each an `incr.mean` or an `incr.conversion`; `missing=` works on both, `cap=` and `floor=` on a mean, and `by=`, `days=`, `covariate=`, `sequential=` and whole clusters are refused.

An arm with no rows yet gets weight if the allocation of `design=` names it. The allocation names the arms; a bandit does not use its shares.

```python
weights = incr.assignment.bandit_weights(
    tasks,
    arm="model",
    unit="task_id",
    design=incr.Randomized(allocation={"haiku": 1, "opus": 1, "sonnet": 1}),
    metrics=[incr.mean("cost"), incr.conversion("clean")],
    minimize="cost",
    require={"clean": {"at_least": 0.90}},
)
weights.arms
```
```text
[{'key': 'haiku', 'weight_bps': 6751}, {'key': 'opus', 'weight_bps': 829}, {'key': 'sonnet', 'weight_bps': 2420}]
```

From sums you already have, pass each arm's results instead.

```python
weights = incr.assignment.bandit_weights(
    {
        "haiku": {"cost": {"n": 80, "mean": 0.23, "sd": 0.20}, "clean": {"n": 80, "successes": 75}},
        "opus": {"cost": {"n": 33, "mean": 8.93, "sd": 9.50}, "clean": {"n": 33, "successes": 33}},
    },
    minimize="cost",
    require={"clean": {"at_least": 0.90}},
)
weights.arms
weights.chance_right_pick
```
```text
[{'key': 'haiku', 'weight_bps': 8644}, {'key': 'opus', 'weight_bps': 1356}]
{'haiku': 0.9049, 'opus': 0.0951}
```

A tenth of the traffic is always split evenly: an arm that fails the bar keeps its part of that tenth, and whatever chance it still has of being the right pick. The weights steer traffic; they do not measure how much better an arm is, and data collected while they change are not an ordinary experiment. `expected` is what the rule believes each arm's average to be: a belief for steering, and no effect. `notes` holds the reader's cautions about a table, such as costs missing more often in one arm than another, and is worth printing; it is empty when the reader has nothing to say. With few or mostly-zero results `chance_right_pick` is too sure: with 12 results in simulations it said 0.65 and was right half of the time. New weights also move some returning users to another arm.

If you draw the arms yourself, draw the even tenth first: with chance `even_bps` / 10000 pick one arm at random, each arm equally likely; otherwise pick from `steered`. `steered` is a list of `{'key', 'weight_bps'}` like `arms`, and `even_bps` is 1000, a tenth. Save which of the two you did for each unit, so that the evenly split traffic can be read apart from the steered traffic later. `steered` gives every arm at least 1 basis point, taken from the largest arm. Over both draws together, each arm's share is its `arms` weight to within two basis points; the largest arms can be lower by about 0.9 more for each arm lifted this way.

**Weights by kind of unit.** Pass `vary_by=` the columns you knew before each unit was assigned, and a bandit finds the groups of units whose weights differ. In this table, free users buy more often on `a` (120 of 200) than on `b` (60 of 200), and pro users the other way round. Visits, 2 or 9, are spread evenly within each cell and change nothing.

```python
import increment as incr
import polars as pl

rows = []
for plan, arm, bought in [
    ("free", "a", 120),
    ("free", "b", 60),
    ("pro", "a", 60),
    ("pro", "b", 120),
]:
    rows += [
        {"plan": plan, "arm": arm, "visits": 2 + 7 * (i % 2), "bought": int(i < bought)}
        for i in range(200)
    ]
users = pl.DataFrame(rows).with_row_index("id")

w = incr.assignment.bandit_weights(
    users,
    arm="arm",
    unit="id",
    metrics=[incr.conversion("bought")],
    maximize="bought",
    vary_by=["plan", "visits"],
)
w.arms
w.to_frame()
```
```text
[{'key': 'a', 'weight_bps': 5000}, {'key': 'b', 'weight_bps': 5000}]
shape: (3, 4)
┌───────────┬───────┬──────┬──────┐
│ segment   ┆ units ┆ a    ┆ b    │
│ ---       ┆ ---   ┆ ---  ┆ ---  │
│ str       ┆ i64   ┆ f64  ┆ f64  │
╞═══════════╪═══════╪══════╪══════╡
│           ┆ 800   ┆ 0.5  ┆ 0.5  │
│ plan=free ┆ 400   ┆ 0.95 ┆ 0.05 │
│ plan=pro  ┆ 400   ┆ 0.05 ┆ 0.95 │
└───────────┴───────┴──────┴──────┘
```

`w.arms` holds everybody's weights, as before. `w.to_frame()` puts them beside each group: its `segment`, its `units`, and each arm's weight. The row with an empty `segment` is everybody. The bandit found `plan=free` and `plan=pro`, and no split on `visits`, because each visit count buys alike within a plan.

**Each user's weights.** `w.to_frame(users)` gives one row per unit: its columns, its `segment`, and each arm's weight. The example passes the first three users. `values="expected"` gives each group's expected value instead, which as above is a belief for steering, not an effect. `backend=` picks the library. With no table passed, the default is the first installed of polars, pandas and pyarrow; with a table passed, it is that table's library.

```python
import increment as incr

w.to_frame(users.head(3))
w.to_frame(users.head(3), values="expected")
w.to_frame(users.head(3), backend="pandas")
```
```text
shape: (3, 6)
┌─────┬──────┬────────┬───────────┬──────┬──────┐
│ id  ┆ plan ┆ visits ┆ segment   ┆ a    ┆ b    │
│ --- ┆ ---  ┆ ---    ┆ ---       ┆ ---  ┆ ---  │
│ u32 ┆ str  ┆ i64    ┆ str       ┆ f64  ┆ f64  │
╞═════╪══════╪════════╪═══════════╪══════╪══════╡
│ 0   ┆ free ┆ 2      ┆ plan=free ┆ 0.95 ┆ 0.05 │
│ 1   ┆ free ┆ 9      ┆ plan=free ┆ 0.95 ┆ 0.05 │
│ 2   ┆ free ┆ 2      ┆ plan=free ┆ 0.95 ┆ 0.05 │
└─────┴──────┴────────┴───────────┴──────┴──────┘
shape: (3, 6)
┌─────┬──────┬────────┬───────────┬──────────┬──────────┐
│ id  ┆ plan ┆ visits ┆ segment   ┆ a        ┆ b        │
│ --- ┆ ---  ┆ ---    ┆ ---       ┆ ---      ┆ ---      │
│ u32 ┆ str  ┆ i64    ┆ str       ┆ f64      ┆ f64      │
╞═════╪══════╪════════╪═══════════╪══════════╪══════════╡
│ 0   ┆ free ┆ 2      ┆ plan=free ┆ 0.599502 ┆ 0.300995 │
│ 1   ┆ free ┆ 9      ┆ plan=free ┆ 0.599502 ┆ 0.300995 │
│ 2   ┆ free ┆ 2      ┆ plan=free ┆ 0.599502 ┆ 0.300995 │
└─────┴──────┴────────┴───────────┴──────────┴──────────┘
   id  plan  visits    segment     a     b
0   0  free       2  plan=free  0.95  0.05
1   1  free       9  plan=free  0.95  0.05
2   2  free       2  plan=free  0.95  0.05
```

**One unit's weights.** `w.for_unit({...})` returns the first group whose conditions the unit meets, and everybody's weights when none does. Groups work only in the process that called `bandit_weights`. A compiled assignment and the JavaScript SDK read `arms`, everybody's weights, so save each draw's arm, its chance and the unit's properties, so that the draw can be checked later.

```python
import increment as incr

w.for_unit({"plan": "pro", "visits": 9}).segment
w.for_unit({"plan": "gold", "visits": 2}).arms
```
```text
'plan=pro'
[{'key': 'a', 'weight_bps': 5000}, {'key': 'b', 'weight_bps': 5000}]
```

A plan of `gold` is in no group, so that unit gets everybody's weights.

**What a property can be.** Text splits on its values: with two, the first and the other; with more, each value splits off and the rest are grouped. A number splits at each of its values, the smallest aside, when there are ten or fewer; otherwise at nine deciles of all units. A truth value splits the units in two, and a decimal is read as the nearest float. A date is refused: use the days since a fixed day, as a number. A unit with no value of a property belongs to no group by it, and `notes` counts those units.

**Which units to learn from.** Take them from your decision log: each unit with the arm it got, its outcome, and its properties as they were when it was assigned. Use units whose outcome has had its time to arrive.

**From a definitions file.** If the properties are `breakouts:` of a warehouse experiment, pass its exposures: `log = incr.warehouse.load("definitions", con).exposures("checkout")`, then `incr.assignment.bandit_weights(log, ..., vary_by=["plan"])`, as [the warehouse guide](warehouse.md) loads definitions.

**Which call.** `incr.targeting.rule` is for a finished two-arm experiment: it fits one regression of the effect on the columns and checks it on users the fit never saw. `vary_by=` on a bandit is for one still running: it cuts the units by the values of each column and gives each cut its own weights. One fits a model; the other cuts values. [Targeting](targeting.md) has the same choice.

**Limit.** The limits of a bandit's weights are in [limitations](../limitations.md#assignment-and-bandits).
