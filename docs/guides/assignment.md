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

Serve the usual product unless `status` is `assigned`. Experiments of one layer never share a user; a holdout keeps its users out of all its targets. Raising only `enrollment_bps` keeps everyone who was already in. A plan takes the share as `enrolled=enrollment_bps / 10_000`, or a share for each day when it is raised ([how many days](planning.md#how-many-days)).

**Turning one arm off.** Keep its weight and serve its users the usual product: the shares do not move, so [looks](looks.md) go on. An arm's weight cannot be zero, and new weights move some users to another arm. Keep recording its users: if the app stops logging them, the shares move and the looks block.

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

The table is a dataframe, a table in a warehouse or a saved `Summary`, and the keywords are those of `incr.summarize`; a bandit compares no arm with another, so it needs no control. To save totals for one, `incr.summarize` still asks for a `control=`: name any arm. The goal and the bar are each an `incr.mean` or an `incr.conversion`; `missing=` works on both, `cap=` and `floor=` on a mean, and `by=`, `days=`, `covariate=`, `sequential=` and whole clusters are refused.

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
