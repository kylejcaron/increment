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

**A bandit's weights.** Pass each arm's results so far; the weights are ready to be an experiment's `arms`.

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

A tenth of the traffic is always split evenly. The weights steer traffic; they do not measure how much better an arm is, and data collected while they change are not an ordinary experiment. With few or mostly-zero results `chance_right_pick` is too sure: with 12 results in simulations it said 0.65 and was right half of the time. New weights also move some returning users to another arm.

If you draw the arms yourself, draw the even tenth first: with chance `even_bps` / 10000 pick one arm at random, each arm equally likely; otherwise pick from `steered`. Save which of the two you did for each unit, so that the evenly split traffic can be read apart from the steered traffic later. Either way, each arm's share is its `arms` weight to within two points, unless an arm was raised from 0. The points come from whichever arm is largest at the time, so tied leaders share them; in total the leaders are short by about 0.9 points for each one.
