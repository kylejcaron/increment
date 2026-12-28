# Overlap: do two experiments disturb each other?

Users are often in several experiments at once. That is fine as long as one does not change the effect of another. Give one row per user and one column per experiment, empty for a user who is not in it.

<details>
<summary>The example: <code>both</code>. The new checkout adds half an order, but not beside the banner</summary>

```python
rng = np.random.default_rng(11)
checkout, banner = rng.random(8000) < 0.5, rng.random(8000) < 0.5
both = pl.DataFrame(
    {
        "user_id": [f"u{n}" for n in range(8000)],
        "checkout": np.where(checkout, "on", "off"),
        "banner": np.where(banner, "on", "off"),
        "orders": rng.poisson(3 + 0.5 * checkout * ~banner + 0.2 * banner),
    }
)
```

</details>

```python
incr.overlap.analyze(
    both,
    arms=["checkout", "banner"],
    controls=["off", "off"],
    unit="user_id",
    metrics=[incr.mean("orders")],
)
```
```text
metric  comparison                off     on       effect   effect_lower  effect_upper  p_value  finding     reason
orders  checkout with banner off  3.0741  3.5477   0.4736   null          null          null     not_tested  not_tested
orders  checkout with banner on   3.1771  3.1605   -0.0167  null          null          null     not_tested  not_tested
orders  banner with checkout off  3.0741  3.1771   0.1030   null          null          null     not_tested  not_tested
orders  banner with checkout on   3.5477  3.1605   -0.3872  null          null          null     not_tested  not_tested
orders  both                      3.0741  3.1605   0.0864   null          null          null     not_tested  not_tested
orders  interaction               0.4736  -0.0167  -0.4903  -0.6529       -0.3276       3.6e-09  lower       null
effects are differences, in the metric's units; 95% intervals
group sizes: not checked, allocations= is not given
not_tested: it is not in compare=, so it has no interval and nothing is concluded
```

`interaction` is how much the first effect changes beside the second experiment. `off` and `on` are the values being compared, on each row.

| Question | Call |
|---|---|
| May we launch both? | give a metric `role="primary"`, and the planned shares in `allocations=`. It passes when both are better than neither, and neither change is shown to do harm beside the other |
| Did everyone get the arm they were assigned? | `delivered=["checkout_seen", "banner_seen"]`, the columns with the arm each user really got, or `None` for an experiment without one. The print counts who got another arm; if anyone did, launching both is `not_evaluated`, because the groups are not what they are called |
| Which of many experiments clash? | `incr.overlap.scan(df, arms=["checkout", "banner", "search"], controls=["off", "off", "off"], unit="user_id", metrics=[incr.mean("orders")])`: every pair, its interaction once |
| Would we see it? | `incr.overlap.simulate(imagined, units=8000, arms=[...], controls=[...], metrics=[...], allocations=[...], seed=1)`, where `imagined` has rows of the outcome you expect in each of the four groups |

Is the assignment a configuration? `compiled.arms("cart", ids)` is the column of an experiment, `compiled` being what `incr.assignment.compile` returns. From a warehouse, join `units()` of each experiment's `incr.Exposures` on the user, and pass the joined table.

**What to know**

- **Name the column of ids in `unit=`.** A user who is in two rows is then refused. Without it nobody notices, and the user counts twice.
- **One change alone may be better than both.** If that is shown, launching both is a `block`, `one_alone_better`. If only the averages say so, it can still `pass`, with `one_alone_looks_better` and a note. The note names the comparison that has the interval, such as `banner with checkout on`; put it in `compare=`, best before you look.
- **Not shown is not absent.** Finding an interaction takes far more users than finding an effect; the print says how large a one may still be there.
- **Small groups are treated with care.** No group counts as less spread than all of them do on average, because a small one can miss the few large orders by chance. A true interaction is found a little less often in return.
- **Name every experiment you would have looked at** in a scan. They share the 5%, and one left out because it looked dull is a hidden second chance.
- **Take only users whose place in every experiment was settled before any of them could act.** If one experiment changes who enters the other, the groups are no longer alike.
