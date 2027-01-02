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

The table is a dataframe, a table in a warehouse or a saved `Summary`, and the keywords are those of `incr.summarize`; a bandit compares no arm with another, so it needs no control, and `incr.summarize` needs none either. The goal and the bar are named by their metric's name, and each metric is an `incr.mean` or an `incr.conversion` in `metrics=`; `missing=` works on both, `cap=` and `floor=` on a mean. `by=`, `trend=`, `sequential=` and `date=` are refused, and so are `alpha=`, `alternative=`, `fdr=`, `segment_correction=` and `segment_fdr=`, as a bandit tests no difference between arms. A goal or bar with `covariate=`, `prior=`, `days=`, `method=` or a margin is refused, and so are whole clusters.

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

A tenth of the traffic is always split evenly: an arm that fails the bar keeps its part of that tenth, and whatever chance it still has of being the right pick. The weights steer traffic; they do not measure how much better an arm is, and data collected while they change are not an ordinary experiment. `expected` is what the rule believes each arm's average to be: a belief for steering, and no effect. `notes` is a tuple of cautions about the table, each with a `code` and a `message`, such as costs missing more often in one arm than another; it is empty when there is nothing to say. With few or mostly-zero results `chance_right_pick` is too sure: with 12 results in simulations it said 0.65 and was right half of the time. New weights also move some returning users to another arm: arms are laid end to end from 0 in key order, so a user whose fixed draw falls where a boundary moved gets the other arm.

If you draw the arms yourself, draw the even tenth first: with chance `even_bps` / 10000 pick one arm at random, each arm equally likely; otherwise pick from `steered`. `steered` is a list of `{'key', 'weight_bps'}` like `arms`, and `even_bps` is 1000, a tenth. Save which of the two you did for each unit, so that the evenly split traffic can be read apart from the steered traffic later. `steered` gives every arm at least 1 basis point, taken from the largest arm. Over both draws together, each arm's share is its `arms` weight to within two basis points, except that the largest arms are short by about 0.9 of a basis point more for each arm lifted this way; a check of the shares should allow for that.

**Weights by kind of unit.** Pass `vary_by=` the columns you knew before each unit was assigned, and a bandit finds groups of units for whom the results point to other weights than everybody's. A group is the units alike on the properties you named; where nothing differs there is no group, and the weights are everybody's, unless arms were handed out by a property (below). In this table, free users buy more often on `a` (120 of 200) than on `b` (60 of 200), and pro users the other way round. Visits, 2 or 9, are spread evenly within each cell and change nothing.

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

`w.arms` holds everybody's weights. Those are the weights of the call without `vary_by=`, unless the table shows that arms were handed out by a property: then each arm's results are compared within that property's values; the note (`compared_within_property`) names the property, and the arms whose results stay as they come, such as one seen at few of its values, like one that entered last week. Without that, an arm given mostly to one kind of user would be credited with that kind's behaviour. `w.to_frame()` gives a row for everybody, with an empty `segment`, and a row for each group: its `units`, and each arm's weight. The bandit found `plan=free` and `plan=pro`, and no split on `visits`, because each visit count buys alike within a plan.

**Each unit's weights.** `w.to_frame(units)` gives one row for each row of `units`: every column of `units` in its order, then `segment`, then each arm's weight, the share of traffic that arm gets for that unit. `values="expected"` gives the rule's belief of each arm's average in the unit's group: a belief for steering, not a measured effect.

```python
import increment as incr
import polars as pl

examples = pl.DataFrame({"id": [7, 8, 9], "plan": ["free", "pro", "gold"], "visits": [2, 9, 2]})
w.to_frame(examples)
w.to_frame(examples, values="expected")
```
```text
shape: (3, 6)
┌─────┬──────┬────────┬───────────┬──────┬──────┐
│ id  ┆ plan ┆ visits ┆ segment   ┆ a    ┆ b    │
│ --- ┆ ---  ┆ ---    ┆ ---       ┆ ---  ┆ ---  │
│ i64 ┆ str  ┆ i64    ┆ str       ┆ f64  ┆ f64  │
╞═════╪══════╪════════╪═══════════╪══════╪══════╡
│ 7   ┆ free ┆ 2      ┆ plan=free ┆ 0.95 ┆ 0.05 │
│ 8   ┆ pro  ┆ 9      ┆ plan=pro  ┆ 0.05 ┆ 0.95 │
│ 9   ┆ gold ┆ 2      ┆           ┆ 0.5  ┆ 0.5  │
└─────┴──────┴────────┴───────────┴──────┴──────┘
shape: (3, 6)
┌─────┬──────┬────────┬───────────┬──────────┬──────────┐
│ id  ┆ plan ┆ visits ┆ segment   ┆ a        ┆ b        │
│ --- ┆ ---  ┆ ---    ┆ ---       ┆ ---      ┆ ---      │
│ i64 ┆ str  ┆ i64    ┆ str       ┆ f64      ┆ f64      │
╞═════╪══════╪════════╪═══════════╪══════════╪══════════╡
│ 7   ┆ free ┆ 2      ┆ plan=free ┆ 0.599502 ┆ 0.300995 │
│ 8   ┆ pro  ┆ 9      ┆ plan=pro  ┆ 0.300995 ┆ 0.599502 │
│ 9   ┆ gold ┆ 2      ┆           ┆ 0.450125 ┆ 0.450125 │
└─────┴──────┴────────┴───────────┴──────────┴──────────┘
```

`gold` is in no group, so its `segment` is empty and it has everybody's weights.

`backend=` picks the library a frame is made in. Without it, a frame made from a table is in that table's library, and one made with no table is in the first installed of polars, pandas and pyarrow. In pandas, `set_index` makes the index of the columns you name, such as the unit and its properties:

```python
import increment as incr

w.to_frame(examples, backend="pandas").set_index(["id", "plan", "visits"])
```
```text
                  segment     a     b
id plan visits                       
7  free 2       plan=free  0.95  0.05
8  pro  9        plan=pro  0.05  0.95
9  gold 2                  0.50  0.50
```

**Serving a unit.** `w.for_unit({...})` gives the weights of the group the unit is in, and everybody's weights when it is in none. Its `arms`, `steered` and `even_bps` are as for any result, and the drawing advice in **A bandit's weights** applies to it. A text value never seen, a missing value or a value of another kind (for a truth property, the number `1` or the text `"yes"`) puts the unit in no group by that property: a group that names the property does not take it, and a unit no group takes gets everybody's weights. Two values of another kind are taken: the texts `"true"` and `"false"` for a truth property, and `True` or `False` for a number, as 1 or 0. No error is raised, so pass `True` or `False` for a truth property, since `1` is a number. Groups serve units only in the process that called `bandit_weights`: a configuration cannot carry them yet, so `incr.assignment.compile` and the JavaScript SDK give every unit everybody's weights (`arms`).

```python
import increment as incr

w.for_unit({"plan": "pro", "visits": 9}).segment
w.for_unit({"plan": "gold", "visits": 2}).arms
```
```text
'plan=pro'
[{'key': 'a', 'weight_bps': 5000}, {'key': 'b', 'weight_bps': 5000}]
```

**What a property can be.** Text splits on its values: with two, the first and the other; with more, each value splits off and the rest are grouped. A number splits at each of its values, the smallest aside, when there are ten or fewer; otherwise at nine deciles of the units with a value. A truth value splits the units in two, named by its values: `paid=false` and `paid=true`, in polars and in pandas alike, with or without a missing value. A whole-number column of 0 and 1 is a number: `paid<1` and `paid>=1`. A decimal is read as the nearest float. A date is refused: use the days since a fixed day, as a number. A column whose values are of more than one kind (text, numbers or truth values) is refused too; pass it as text. A unit with no value of a property is in no group by it, and `notes` has a `missing_property` note counting those units.

**Which units to learn from.** Learn from your own decision log: for each unit, the arm it got, its outcome, and the properties you passed when it was assigned, as they were then, since properties read later can differ. Keep in `vary_by` every property you have ever served by: a property left out is one the call cannot see, so arms handed out by it go unnoticed. If you draw the arm yourself, save the chance it was drawn with: the arm's `weight_bps` in the `arms` of the unit's group, over 10,000. Use only units whose outcome has had its time to arrive: a missing outcome is refused, unless the metric says `missing="zero"`, which reads it as a no, or `missing="skip"`, which leaves that unit out of the estimate.

**From a definitions file.** If the properties are `breakouts:` of a warehouse experiment, pass its exposures and name the goal's metric by keyword: `log = incr.warehouse.load("definitions", con).exposures("checkout")`, then `incr.assignment.bandit_weights(log, metrics=[incr.conversion("bought")], maximize="bought", vary_by=["plan"])`, as [the warehouse guide](warehouse.md) loads definitions. The experiment's own spec says how to test it, which a bandit does not do, so it is refused. Take the property from a source with a row for every unit: one that holds only buyers leaves the others without a value, and a note says how many lack it.

**Which call.** `incr.targeting.rule` is for a finished two-arm experiment: it fits one regression of the effect on the columns and checks it on users the fit never saw. `vary_by=` on a bandit is for one still running: it finds the groups of units whose results point to other weights, and gives each its own. One fits a model; the other finds groups. [Targeting](targeting.md) has the same choice.

**Limit.** [Limitations](../limitations.md#assignment-and-bandits) says what a group's chances are worth, when a group is found by chance, and what a call costs.

To show two rankers' lists as one, merge them with `incr.assignment.interleave`; [interleaving](interleaving.md) has the example.
