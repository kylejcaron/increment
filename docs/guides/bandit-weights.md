# Steer traffic with a bandit

A bandit sends more work to the option that is doing better, while it is still
learning which option that is. `bandit_weights` turns each option's results so
far, and a goal, into the share of new work each option should get.

This page uses three words:

- An **arm** is one of the options you choose between, such as a model.
- A **unit** is one piece of work that goes to one arm, such as a task.
- A **bar** is a level an arm's average must reach, such as "clean at least
  90% of the time".

## When to use it

| You want to | Use |
|---|---|
| Send less work to the worse arm while you learn which one it is | A bandit, as on this page |
| Know how big the difference between the arms is | A fixed split, sized with [`increment.power`](power-analysis.md) |

A bandit steers work. It does not measure the difference between arms.

## Compute weights and assign

Two models have been doing tasks. Haiku cost $0.23 a task on average, and 75 of
its 80 reviewed tasks were clean. Opus cost $8.93, and all 33 of its reviewed
tasks were clean. The goal below says: use the cheapest arm whose tasks are
clean at least 90% of the time.

```python
from increment.assignment import bandit_weights, compile_allocation

update = bandit_weights(
    {
        "haiku": {
            "cost": {"n": 80, "mean": 0.23, "sd": 0.20},
            "clean": {"n": 80, "successes": 75},
        },
        "opus": {
            "cost": {"n": 33, "mean": 8.93, "sd": 9.50},
            "clean": {"n": 33, "successes": 33},
        },
    },
    minimize="cost",
    require={"clean": {"at_least": 0.90}},
)
for name, value in update.items():
    print(f"{name}: {value}")

evaluator = compile_allocation(
    {
        "protocol": 1,
        "revision": update["revision"],
        "layers": [],
        "experiments": [{"key": "impl_model", "enrollment_bps": 10_000, "arms": update["arms"]}],
    }
)
decision = evaluator.decide("impl_model", "task-118")
print(decision["arm"], decision["arm_bps"])
```

<!-- output -->
```text
revision: bandit-c78295e05fd2aba6
arms: [{'key': 'haiku', 'weight_bps': 8644}, {'key': 'opus', 'weight_bps': 1356}]
chance_clears_bar: {'haiku': 0.9048, 'opus': 0.9992}
chance_right_pick: {'haiku': 0.9049, 'opus': 0.0951}
haiku 8644
```

Weights are in basis points: 10,000 means 100%, so Haiku gets 86.44% of new
units. `decide` gave `task-118` to Haiku, and `arm_bps` is the weight Haiku had
then.

| Output | What it is |
|---|---|
| `arms` | Each arm's weight, sorted by key. Pass it to `compile_allocation` as it is. |
| `revision` | A name for the weights. The same weights always give the same `revision`, and different weights give a different one. It does not say which results the weights came from, so save the results and the goal you passed with each update if you want to know that later. |
| `chance_clears_bar` | The chance that each arm's true average meets the bar. It is `None` when the goal has no bar. |
| `chance_right_pick` | The chance that each arm is the one the goal asks for. |

The two chances are rounded to 4 decimals. They come from a simple model and
are for display, not a basis for a launch decision.

The weights follow two rules:

- **One unit in ten explores.** It goes to an arm picked evenly, whatever the
  results say. So every arm keeps at least 1,000 basis points divided by the
  number of arms, rounded down: 500 each with two arms. An arm that starts
  with bad luck can recover.
- **The other nine follow `chance_right_pick`.** Haiku's weight is 500 plus
  90% of its chance of being the right pick.

The same results always give the same weights.

## Summarize your results

`bandit_weights` reads a summary of each arm, not one row per unit. A metric is
one of two kinds:

| Kind of metric | Summary |
|---|---|
| A number per unit, such as cost | `{"n": count, "mean": average, "sd": spread}` |
| Yes or no per unit, such as clean | `{"n": count, "successes": count of yes}` |

`sd` is the standard deviation, a number that says how spread out the values
are. In `pandas`, `.std()` computes it. Use `None` when the arm has fewer than
two results. Counts are whole numbers. A value may be a `Decimal`, as a
warehouse often returns for money.

If you keep a table with one row per unit, the block below builds the
summaries. A metric stays empty until its result is known. Three arms are
declared, and `sonnet` has no rows yet.

```python
import pandas as pd

from increment.assignment import bandit_weights

units = pd.DataFrame(
    {
        "unit": ["task-1", "task-2", "task-3", "task-4", "task-5"],
        "arm": ["haiku", "haiku", "haiku", "opus", "opus"],
        "cost": [0.21, 0.30, 0.18, 9.40, 7.10],
        "clean": [True, True, None, True, None],
    }
)


def number(values):
    values = values.dropna()
    return {
        "n": len(values),
        "mean": values.mean() if len(values) else 0.0,
        "sd": values.std() if len(values) > 1 else None,
    }


def yes_no(values):
    values = values.dropna()
    return {"n": len(values), "successes": int(values.sum())}


ARMS = ["haiku", "opus", "sonnet"]
results = {}
for arm in ARMS:
    rows = units[units["arm"] == arm]
    results[arm] = {"cost": number(rows["cost"]), "clean": yes_no(rows["clean"])}

update = bandit_weights(results, minimize="cost", require={"clean": {"at_least": 0.90}})
shares = {arm["key"]: arm["weight_bps"] for arm in update["arms"]}
print(shares)
assert shares["sonnet"] > 0
```

<!-- output -->
```text
{'haiku': 6071, 'opus': 968, 'sonnet': 2961}
```

- **Go through the arms you declared, not the arms in the table.** Grouping
  the table by arm would leave `sonnet` out. An arm left out of the call
  raises no error and gets no units, so compare the arms the function returns
  with your declared list.
- **An arm with no results is valid.** Its `n` is 0. It is treated like an
  average arm with wide uncertainty, so it can get more than an even share at
  first.
- **Name the table's columns when you create it.** Then the summary also
  works before any unit has finished.
- **Each metric is averaged over the units that have it.** Haiku's cost covers
  three tasks and its clean rate covers two. The two averages can describe
  different units.
- **Only the metrics the goal names are read.**

## Update as results arrive

This loop decides five units, records their results, and computes the weights
again. To stay short it uses a simpler goal, the arm that is clean most often,
and it learns each result at once. In real use, results arrive later.

```python
import random

from increment.assignment import bandit_weights, compile_allocation

CLEAN_RATE = {"haiku": 0.80, "opus": 0.95}  # the truth, which you would not know
rng = random.Random(0)
results = {arm: {"clean": {"n": 0, "successes": 0}} for arm in CLEAN_RATE}
saved = []

for start in range(0, 30, 5):
    update = bandit_weights(results, maximize="clean")
    print(f"after {start:>2} units:", {arm["key"]: arm["weight_bps"] for arm in update["arms"]})
    evaluator = compile_allocation(
        {
            "protocol": 1,
            "revision": update["revision"],
            "layers": [],
            "experiments": [
                {"key": "impl_model", "enrollment_bps": 10_000, "arms": update["arms"]}
            ],
        }
    )
    for task in range(start, start + 5):
        unit_id = f"task-{task}"
        decision = evaluator.decide("impl_model", unit_id)
        saved.append(
            {
                "unit": unit_id,
                "arm": decision["arm"],
                "arm_bps": decision["arm_bps"],
                "revision": decision["revision"],
            }
        )
        clean = results[decision["arm"]]["clean"]
        clean["n"] += 1
        clean["successes"] += rng.random() < CLEAN_RATE[decision["arm"]]

print(saved[-1])
```

<!-- output -->
```text
after  0 units: {'haiku': 5000, 'opus': 5000}
after  5 units: {'haiku': 3370, 'opus': 6630}
after 10 units: {'haiku': 3884, 'opus': 6116}
after 15 units: {'haiku': 3660, 'opus': 6340}
after 20 units: {'haiku': 580, 'opus': 9420}
after 25 units: {'haiku': 556, 'opus': 9444}
{'unit': 'task-29', 'arm': 'opus', 'arm_bps': 9444, 'revision': 'bandit-ffa4b9d5f2396ee5'}
```

With no results the split is even. Haiku's share falls after unit 15, when
three of its next four tasks are not clean.

Four rules:

1. **Call again whenever new results are in.** No schedule is required. The
   simulations under [Limits](#limits) updated after every unit, with results
   arriving 3 units late.
2. **Decide each unit once.** Save the decision with the unit ID, its `arm_bps`
   and the `revision`, and serve the saved arm from then on. The weights change
   at every update, so asking again later can give a different arm. See
   [Decide once, then deliver](assign-experiments.md#decide-once-then-deliver).
3. **Read the current weights and decide in one step,** such as one database
   transaction. Then no unit is decided under weights that have been replaced.
4. **Keep the bandit's `revision` when a configuration holds several
   experiments.** Give the configuration its own revision, and save the
   bandit's `revision` beside each decision.

## Set the goal

| Choice | What you write | What it means |
|---|---|---|
| Smaller or larger | `minimize="cost"` or `maximize="clean"` | Give exactly one: the metric to make as small, or as large, as possible. |
| A bar, or none | `require={...}`, or leave it out | With a bar, an arm with a 60% chance of clearing it is treated as a candidate 60% of the time. Without one, every arm is always a candidate. |
| Which side of the bar | `{"clean": {"at_least": 0.90}}` or `{"minutes": {"at_most": 10}}` | The bar applies to the arm's average. For a yes or no metric, that is its rate. |
| No arm clears the bar | Nothing | The work goes to the arm that does best on the bar's metric: the cleanest arm in the first example. |

Every arm must report the metrics the goal names. Only one bar is allowed. To
hold two limits at once, combine them into one yes or no metric, such as
"clean and under 10 minutes".

## How the share follows the evidence

This table uses two arms and a 90% bar. The expensive arm has 10 clean results
out of 10, and the costs are those of the first example. Each row is a
different record for the cheap arm.

| Cheap arm so far | Chance it clears 90% | Its share |
|---|---|---|
| 5 of 5 clean | 95% | 88% |
| 9 of 10 | 61% | 60% |
| 27 of 30 | 56% | 56% |
| 17 of 20 | 30% | 32% |
| 16 of 20 | 12% | 16% |
| 14 of 20 | 1% | 6% |

<!-- invisible-code-block: python
table = {
    (5, 5): (95, 88),
    (9, 10): (61, 60),
    (27, 30): (56, 56),
    (17, 20): (30, 32),
    (16, 20): (12, 16),
    (14, 20): (1, 6),
}
for (successes, n), (chance, share) in table.items():
    row = bandit_weights(
        {
            "cheap": {
                "cost": {"n": n, "mean": 0.23, "sd": 0.20},
                "clean": {"n": n, "successes": successes},
            },
            "expensive": {
                "cost": {"n": 10, "mean": 8.93, "sd": 9.50},
                "clean": {"n": 10, "successes": 10},
            },
        },
        minimize="cost",
        require={"clean": {"at_least": 0.90}},
    )
    assert round(100 * row["chance_clears_bar"]["cheap"]) == chance
    assert (row["arms"][0]["weight_bps"] + 50) // 100 == share
-->

The share follows the chance of being the right pick, which also depends on
the other arm. So it is close to, but not exactly, 5% plus 90% of the chance
shown.

Five results are too few to trust the 95% in the first row. An arm with no
results on the bar's metric shows `None` instead of a chance. Its weight is not
affected.

## Limits

The first three limits were measured in simulated runs of 200 units with a 90%
bar. 60% of units returned a clean or not-clean result, results arrived 3 units
late, and each simulated figure averages 400 runs. The first two had two arms:
a cheap one at $0.23 a unit, and one at $12.14 that cleared the bar. These
simulations were run while the function was designed, and the package's tests
do not reproduce them. Read the figures as the size of each effect, not as
exact values.

- **A good arm close to the bar is slow to win.** The expensive arm always
  keeps 5% of the units, so the lowest possible cost was $0.83 a unit. A cheap
  arm that was truly clean 97% of the time cost $1.33 a unit after the first
  100 units. At 94% it cost $2.97. At 91% it cost $5.23 and had stopped
  improving by unit 200. The function cannot be sure such an arm clears the
  bar, so the expensive arm keeps a share.
- **An arm just under the bar is slow to lose.** At 88%, the cheap arm still
  got about 40% of the work after 100 units.
- **Many arms need many units.** Eight arms were all 95% clean. One cost $0.23
  and the others from about $3.64 to $18.21. The cheapest got 19% of the first
  20 units and 51% of units 41 to 60.
- **A much more expensive arm blurs the difference between cheap ones.** Every
  arm starts from the average and spread of all arms together, so one very
  expensive arm makes the cheap ones look less certain. Take `haiku` with 80
  results (mean 0.23, `sd` 0.20) and `mini` with 40 (mean 0.10, `sd` 0.08).
  With `minimize="cost"`, `mini` has a chance of 1.0 of being the right pick.
  Add `opus` with 33 results (mean 8.93, `sd` 9.5) and that chance drops to
  0.678. So a new cheap arm can look worse than an established one at first:
  here `mini` trails `haiku` until it has about 15 results. The effect fades
  as results arrive.
- **Exploring has its own cost.** With the first example's averages, the
  lowest reachable cost is $0.67 a unit, against $0.23 for Haiku alone. The
  exploring share is fixed at 10%, and it ends only when you
  [stop the bandit](#stopping).
- **Work that changes over time can mislead.** Each arm's units come from
  different periods, so plain averages can compare unlike work. Summarize only
  recent results before you call, and treat a new model version as a new arm.
- **An arm's two metrics are treated as unrelated.** The chance of clearing
  the bar and the chance of being best on the goal's metric are worked out
  separately and multiplied. If an arm's cheap units are also its less clean
  ones, the chances are a little off. This has not been measured.
- **At most 50 arms.** Time grows with the square of the number of arms. A call
  took about 0.1 s for the first call with 2 arms and 0.01 s after that, 0.2 s
  for 10 arms, 0.7 s for 20 and 4 s for 50.
- **Size limit.** A mean, an `sd` and a bar must each be 0, or from `1e-100`
  to `1e100` in size. A count can be at most `10**12`, a trillion.

<!-- invisible-code-block: python
cheap = {
    "haiku": {"cost": {"n": 80, "mean": 0.23, "sd": 0.20}},
    "mini": {"cost": {"n": 40, "mean": 0.10, "sd": 0.08}},
}
opus = {"cost": {"n": 33, "mean": 8.93, "sd": 9.5}}
assert round(bandit_weights(cheap, minimize="cost")["chance_right_pick"]["mini"], 3) == 1.0
with_opus = bandit_weights({**cheap, "opus": opus}, minimize="cost")["chance_right_pick"]
assert round(with_opus["mini"], 3) == 0.678
for n, ahead in ((10, False), (20, True)):
    new = {"cost": {"n": n, "mean": 0.10, "sd": 0.08}}
    chance = bandit_weights(
        {"haiku": cheap["haiku"], "mini": new, "opus": opus}, minimize="cost"
    )["chance_right_pick"]
    assert (chance["mini"] > chance["haiku"]) is ahead
-->

## Stopping

Exploring never ends by itself. To stop, stop calling the function and send
every new unit to one arm. That decision is yours, and the chances do not back
it. To confirm the difference first, run a fixed split sized with
[`increment.power`](power-analysis.md).

## With other features

- **Reports from `run()`.** Each unit's odds depended on earlier results, so
  set `allocation_scheme="adaptive"` on the design. This records how units
  were assigned. It does not correct the ranges around a difference, which do
  not hold for these units. Use a fixed split when the size of the difference
  matters.
- **What a unit is.** Give one value per assigned unit. If you assign tasks,
  summarize one value per task, not one per commit.
- **Extreme values.** You may cap values before you summarize them. Fix the
  cap in advance, not from the results.
- **Groups of units.** Call the function once per group, each with its own
  results.
- **Logged-policy evaluation.** For now the saved decisions are for your own
  records.
  [Logged-policy evaluation](logged-policy.md#assumptions-and-guarantee) does
  not support weights that change as results arrive, and it refuses a log that
  records each update as its own version.

## Refusals

Bad input is refused before anything is calculated. The error is an
`InvalidRequestError` with one of two codes. Its `context` names the `field`
that is wrong and the `reason`.

[`bandit.invalid_goal`](../reference/error-codes.md#bandit.invalid_goal) means
the goal cannot be used:

- both or neither of `minimize` and `maximize`;
- more than one bar;
- a metric that no arm reports;
- a bar on the goal's own metric;
- a bar not written as `at_least` or `at_most`;
- a bar that is not a number within the [size limit](#limits);
- a bar for a yes or no metric that is not above 0 and below 1.

[`bandit.invalid_results`](../reference/error-codes.md#bandit.invalid_results)
means the results cannot be used:

- fewer than 2 arms, or more than 50;
- an arm key that is not a nonempty string of valid text;
- an arm that lacks a metric the goal names;
- a metric that is a number in one arm and yes or no in another;
- a missing or unknown field in a summary;
- a count that is negative, not whole, or above `10**12`;
- more `successes` than `n`;
- a mean that is not a number within the size limit, when the arm has results;
- an `sd` that is missing, negative or not a number within the size limit,
  when the arm has two or more results.

This call puts the bar on the goal's own metric:

```python
from increment.assignment import bandit_weights
from increment.errors import InvalidRequestError

results = {
    "haiku": {"clean": {"n": 80, "successes": 75}},
    "opus": {"clean": {"n": 33, "successes": 33}},
}
try:
    bandit_weights(results, maximize="clean", require={"clean": {"at_least": 0.90}})
except InvalidRequestError as error:
    print(error.code)
    print(error.context["field"])
    print(error.context["reason"])
```

<!-- output -->
```text
bandit.invalid_goal
require
must name a metric other than the one to maximize
```
