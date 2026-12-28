# Logged policies: would another policy have earned more?

You logged decisions made with known chances, such as which of two offers a user saw. Then you can estimate what a different policy would have earned, without running it.

<details>
<summary>The example: <code>log</code>. 200 users, three decisions each; offer B is better where <code>x</code> is 0</summary>

```python
rng = np.random.default_rng(7)
users = np.repeat(np.arange(200), 3)
x = rng.integers(0, 2, 600)
action = rng.choice(["A", "B"], 600)
reward = rng.random(600) < 0.4 + np.where(x == 0, 0.2, -0.2) * (action == "B")
asked_at = np.datetime64("2025-03-01T09:00", "us") + np.tile(np.arange(3), 200) * np.timedelta64(
    1, "h"
)
log = pl.DataFrame(
    {
        "user_id": users,
        "step": np.tile([1, 2, 3], 200),
        "asked_at": asked_at,
        "offers": ["A,B"] * 600,
        "offer": action,
        "chance": 0.5,
        "revenue": reward.astype(float),
        "x": x,
    }
)
```

</details>

```python
Table = incr.logged_policy.Table
old = Table("coin", "v1", default={"A": 0.5, "B": 0.5})
new = Table("by_x", "v1", {0: {"A": 0.2, "B": 0.8}, 1: {"A": 0.8, "B": 0.2}}, context_key="x")
trace = incr.logged_policy.read(
    log,
    logging=old,
    context="x",
    unit="user_id",
    decision="step",
    time="asked_at",
    candidates="offers",
    action="offer",
    propensity="chance",
    reward="revenue",
)
incr.logged_policy.compare(trace, target=new, reference=old)
```
```text
target  reference  diff    diff_lower  diff_upper  confidence  p_value  finding  reason
0.4814  0.4167     0.0648  0.0244      0.1051      0.95        0.0018   better   null
```

The log has one row per decision. A keyword names each column; `context=` names what else a policy may look at. Say `closed=`, `logger=` and `version=` too if you logged when a reward was final and which policy decided: `read` then checks both. `target` and `reference` are the average reward per decision under each policy, `diff` the gain.

**It holds only if** the logging policy never changed, its chances are the ones really used, every user has all decisions and rewards in the log, users do not affect each other, and every action it could take had a chance of at least 0.05. The interval is for one look at a finished log. There are no numbers, and `reason` says why, with fewer than 20 users, with a new policy so different that fewer than 20 are left in effect (`.to_frame()` shows at which decision), or when fewer than 10 users under either policy have an uncommon reward, such as a purchase.

**Skewed amounts need more.** In simulations with about 20 buyers under the new policy, a 95% interval for the amount spent held the truth only about 90% of the time, and nearly every miss made the new policy look worse than it is. With 100 buyers it was 93%. For bought or not, it was 95% with 20.
