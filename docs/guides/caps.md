# Caps: when a few huge values drown the rest

`cap=` cuts each user's value to a number, `floor=` raises it to one. Take the number from earlier data, never from the result you are about to read.

<details>
<summary>The example: a treatment that makes 2% of users spend six times more</summary>

```python
rng = np.random.default_rng(4)
new = np.arange(4000) % 2
usual = rng.lognormal(2.5, 0.9, 4000)
last_month = pl.DataFrame({"revenue": (usual * rng.lognormal(0, 0.4, 4000)).round(2)})
big = np.where((new == 1) & (rng.random(4000) < 0.02), 6.0, 1.0)
sales = pl.DataFrame(
    {
        "variant": np.where(new, "treatment", "control"),
        "revenue": (usual * rng.lognormal(0, 0.4, 4000) * big).round(2),
    }
)
```

</details>

```python
cap = last_month["revenue"].quantile(0.99)
incr.analyze(
    sales,
    arm="variant",
    control="control",
    metrics=[
        incr.mean("revenue"),
        incr.mean("revenue", cap=cap, name="revenue_capped"),
    ],
)
```
```text
metric          arm        control  treatment  effect  effect_lower  effect_upper  p_value  finding
revenue         treatment  19.7568  21.6820    0.0974  0.0089        0.1938        0.0303   higher
revenue_capped  treatment  19.3711  20.1672    0.0411  -0.0265       0.1135        0.24     inconclusive
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
note: revenue_capped: values above 116.44 cut to it (control 18 of 2000, 0.9%; treatment 35 of 2000, 1.75%): the effect is on the limited values
```

**The capped row answers another question:** the effect on revenue up to the cap. Here the effect lies above it, and the cap hides it; the note shows that twice as many values were cut in treatment. When the effect really is on ordinary users, the cap makes it far easier to find. Decide beforehand which row you act on.

A cap applies to a user's whole value, after `missing=`. The covariate is not capped. It does not go with `trend=`; for a ratio, cap the numerator's column yourself.

## Where the cap comes from

Choose it from earlier users, before the experiment starts, and write the number into the call:

```python
past = last_month  # earlier users, the same kind of table
cap = past["revenue"].quantile(0.999)
metric = incr.mean("revenue", cap=cap, name="revenue_capped")
```

Not a percentile of the experiment itself: treatment moves that percentile, so the cap would depend on the result it judges. Taken in each arm, it doubled the false alarms in a simulation: 9.8% against 5% (10,000 users per arm, one in ten buying, 3,000 experiments).

A cap costs accuracy: in a simulation with a true +20% effect, the capped estimate read +17.6%, and the effect was found in 42% of experiments, against 31% without the cap.
