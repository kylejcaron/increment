# Compare time without an event at a fixed horizon

Use this estimator when some assigned units stop being observed before you know whether they had an event. It estimates **restricted mean event-free time**: the average time without the event, counting at most the chosen horizon for each unit. The effect is treatment minus control, in the original time units. A positive effect means more time without the event, which could be good for a failure and bad for a purchase.

## Prepare one row per assigned unit

Before looking at outcomes, choose the first qualifying event, the maximum elapsed time (the horizon), the data cutoff and the time units. Start each unit's clock at randomized assignment. Keep the assignment roster and the frozen data cutoffs used to establish event times and follow-up.

For each assigned unit, record its arm and elapsed time to the observed event, or its last known event-free time if the event has not been observed. The second case is **right censoring**. Include early censors rather than deleting them or counting them as event-free through the horizon. If an event and a censor share a recorded time, the estimator counts events while the censored units are still at risk. A known event exactly at the horizon does not change the restricted mean.

Censoring must be independent of time to the event within each arm. Staggered enrollment can give units different follow-up under a common cutoff, but that cutoff is not enough if enrollment date is related to the event risk. The estimator cannot diagnose this assumption from the rows. Do not use it for units selected on their eventual event time.

## Estimate and interpret the difference

```python
from increment.estimators import EventTimeUnit, estimate_delayed_outcome

observations = {
    "control": [(1, True), (2, False), (2, False), (3, True)],
    "treatment": [(4, False)],
}
rows = [
    EventTimeUnit(unit_id=f"{arm}/{i}", arm=arm, duration=days, event_observed=event)
    for arm, group in observations.items()
    for i, (days, event) in enumerate(group)
]
result = estimate_delayed_outcome(rows, horizon=4, control="control", treatment="treatment")
print(result.control.restricted_mean, result.treatment.restricted_mean)  # 2.5 4.0
print(result.effect, result.interval_unavailable_reason)  # 1.5 no_estimated_variability
```

The estimate integrates the Kaplan–Meier survival curve, the estimated fraction still event-free at each time. The control curve reaches zero at day 3, so it does not need another unit under observation at day 4. If the last control row were censored on day 3 instead, the estimator would raise `estimation.delayed_outcomes.insufficient_followup` and identify the arm and last observed duration. It does not extend an unsupported positive curve.

When no unit drops out before the horizon, the effect is the difference in
average observed event-free time, capped at the horizon. Use `effect` rather
than subtracting the separately rounded arm means.

When available, `interval` is a two-sided approximate normal interval using the arms' separate Greenwood variance estimates. The point estimate can be available with no interval: the estimator needs positive estimated variability and at least ten informative pre-horizon events in each arm. An event is informative for this check if it contributes to Greenwood variance; a final event that brings survival to zero contributes none. Passing these checks does not establish coverage, even among trials that produce intervals.

In [synthetic checks](../validation.md#delayed-outcome-intervals), nearly all
trials with sparse events withheld their interval. The better-observed
profile met both the availability and coverage criteria.

This is a single fixed-horizon estimate for independent assigned units. It does not estimate eventual event probability or a retention band, and it does not support delayed entry, clusters, covariate adjustment, breakouts, repeated looks, or simultaneous inference.
