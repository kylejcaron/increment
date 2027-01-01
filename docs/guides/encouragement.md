# Encouragement: you can offer, not make them

You sent an email at random; some people clicked. Comparing clickers with the rest compares two kinds of people. The random email is what lets you measure the effect of clicking.

<details>
<summary>The example: <code>people</code>. 10% click anyway, 40% only if emailed; a click is worth 2</summary>

```python
rng = np.random.default_rng(3)
arm = np.where(rng.random(3000) < 0.5, "control", "email")
kind = rng.random(3000)
clicked = (kind < 0.1) | ((kind < 0.5) & (arm == "email"))
people = pl.DataFrame(
    {
        "variant": arm,
        "clicked": clicked,
        "spend": 5 + 3 * (kind < 0.1) + 2 * clicked + rng.normal(0, 2, 3000),
    }
)
```

</details>

```python
incr.analyze(
    people,
    arm="variant",
    control="control",
    metrics=[incr.mean("spend", better="higher")],
    design=incr.Encouragement(uptake="clicked", exclusion="an unopened email changes nothing"),
)
```
```text
metric  estimand  arm    control  effect  effect_lower  effect_upper  scale  p_value    finding
null    uptake    email  0.1147   0.3718  0.3416        0.4019        diff   2.83e-116  higher
spend   itt       email  5.5610   0.1243  0.0899        0.1598        lift   1.74e-13   better
spend   late      email  5.0543   1.8595  1.4318        2.2872        diff   1.58e-17   better
95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

| `estimand` | The effect of | On |
|---|---|---|
| `uptake` | the email on clicking | everyone |
| `itt` | the email on spend | everyone |
| `late` | clicking on spend | those who click only because of the email. `control` and `treatment` are their averages |

**`late` rests on a reason only you can give:** the email changes spend through the click and in no other way. If it also reminds people of your shop, `late` is too large. Write the reason in `exclusion=`; without it you get the other two rows.

| Option | Values | Default |
|---|---|---|
| `uptake`, `uptake_days` | the 0/1 column; count it only within so many days. Without a trend or looks, a table of days counts a user whose window is not over as it stands; with `trend='completed'`, with looks or from a warehouse log, the window must be over | required; ever |
| `one_sided` | `True`: control cannot take it up, and the data must show none | `False` |
| `min_first_stage_z` | how clearly the email must move clicking before `late` is given | `4.0` |
| `allocation`, `scheme`, `cluster` | as for `incr.Randomized` | |

When the email hardly moves clicking, `late` reads `weak_first_stage` and has no number: read `itt`. A look during the experiment gives no `late` either.
