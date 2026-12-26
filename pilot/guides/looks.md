# Looks: stop when you know

The plan is written once, before the first outcome is read. Then every look is one call, and you may stop at any of them.

```python
half = incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}, scheme="independent")
plan = incr.Spec(
    arm="variant", control="control", unit="user_id", exposed="enrolled_on", design=half,
    metrics=[incr.conversion("purchased", role="primary", better="higher"), incr.conversion("refunded")],
    sequential=incr.Sequential(method="exact"),
)
look = incr.analyze(df.head(10_000), plan)
look.save("checkout.look")
look = incr.analyze(df, previous=incr.load("checkout.look"))
look
```
```text
metric     arm        effect   effect_lower  effect_upper  scale  confidence  finding       reason
purchased  treatment  0.0214   -0.0231       0.0680        lift   0.95        inconclusive  null
refunded   treatment  -0.0275  -0.3589       0.4731        lift   0.95        inconclusive  null
decision: block (primary_inconclusive)
arm sizes: consistent
primary_inconclusive: a primary is not shown to differ, or to stay within its margin
```

| `method=` | For | Holds |
|---|---|---|
| `"exact"` | conversions | at every look, however few the users; it needs [far more of them](planning.md) to find the same lift |
| `"asymptotic"` | means, ratios, conversions, covariates; one treatment arm | from 20 users in each arm; before that there is no verdict |

**`"asymptotic"` needs equal arms when values are skewed.** At equal shares it raised a false alarm in at most 4.5% of simulated experiments at `alpha=0.05`. With skewed values and a 20/80 split it was up to 15%. The note `skewed_for_looks` tells you when; no look without the note was above 5%. Set `expected_units` to the number of users at which you expect to decide: the interval is narrowest there.

**Each look passes everyone so far,** with outcomes that no longer change. If an earlier user's value is another one, or a user is gone, the look is refused:

```python
incr.analyze(df.with_columns(purchased=pl.lit(True)), previous=look)
```
```text
InvalidData: data='a changed table': a unit of the look before now has another value of a metric or covariate
  changed:     values
  unit_number: 2
  try:         data=<the table as the look before read it, with the new units after> or a new sequence of looks, without previous=
  code:        changed_look
```

Leaving `previous=` out starts a new sequence with a new 5%, and nothing can notice that for you.

**Freeze a metric** whose users are complete while the others go on: `incr.analyze(df, previous=look, freeze=["refunded"])`. It keeps the users of the look before, for good.

With `by=`, name the segments beforehand: `incr.Sequential(method="exact", segments={"country": ["us", "eu", "apac"]})`.
