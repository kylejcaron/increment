# Sitewide: what is it worth?

A lift among the users in the experiment is not a lift of the whole site. If the experiment saw 5% of revenue, a lift of 6% there moves the site by 0.3%.

```python
result = incr.analyze(df, arm="variant", control="control", metrics=[incr.mean("revenue")])
incr.sitewide.impact(
    result, metric="revenue", site_total=5_000_000
)  # the site's revenue over the same days
```
```text
metric   arm        site_total  baseline  diff     diff_lower  diff_upper  lift    lift_lower  lift_upper  confidence  reason
revenue  treatment  5000000     4990968   18216.9  8851.7077   27582.1     0.0036  0.0018      0.0055      0.95        null
diff: the gain had all 20,000 enrolled units had the arm, on the days site_total= covers, which must be those of the units' values
lift: that gain as a share of the baseline, in which nobody was treated
the enrolled units had 6.7% of the site's revenue
assumed: people outside the experiment do not react: what they did is in the site's total as it was, and any effect on them would come on top
assumed: it is about the days measured, and says nothing of other days
the intervals are not corrected for other metrics, arms or looks
```

`baseline` is what the site would have had with nobody treated, `diff` the gain had every enrolled user been treated. The lines below the table are what you take for granted when you use the number.

**Give the right total:** everybody's, the enrolled users included, over the experiment's days. The line with the enrolled users' share is the check: if it looks wrong, the total is of other days. A total below what the enrolled users alone had gets a note.

| You have | You write |
|---|---|
| a finished result of one mean, one treatment arm | as above |
| a ratio, several arms, or whole clusters | the table instead of the result: `incr.sitewide.impact(df, arm="variant", control="control", metrics=[incr.ratio("revenue", "orders")], site_total={"revenue": 5_000_000, "orders": 400_000})` |
| the events in a warehouse | `incr.sitewide.impact(exposures, spec, metric="revenue")`: the totals are read, from `start` to `end` |

**What to know**

- It is about the days measured. It says nothing about next year, and nothing about users outside the experiment, who are counted as unchanged.
- A metric with `days=`, `cap=` or `floor=` is refused, because no total of the site has that limit. For a conversion, count the events and take their mean.
- If whole shops were treated, everyone in them must be enrolled; otherwise the lift comes out too small, and a ratio can be wrong either way.
- With `trigger=` the gain is that of the triggered users only.
- An experiment with looks (`sequential=`) is refused: this interval is for one reading, at an end fixed beforehand.
