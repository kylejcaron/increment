# Measure program impact against a randomized comparison

Decide what you want to measure before you assign units. A holdout from a bundle and a comparison of two decision policies answer different questions.

| Question | What to randomize | What the result means |
| --- | --- | --- |
| What did this bundle change? | Offer the named bundle to one group and hold it back from the other. | Difference in mean outcomes per eligible assigned unit, whether or not it used the bundle. |
| What did this decision policy change? | Assign independent units, such as markets, to two named policies. | Difference in mean outcomes per assigned market, even if a market launched nothing. |

If you randomized a bundle, don't call the result the value of your decision policy. [Counting declared winners and observed launches](portfolio-decisions.md) does not measure impact.

## Compare a bundle with its holdout

Start with the original assignment roster, not the list of users who received a change. Use one measured outcome per assigned unit over the same window. Here six subscribers were independently assigned before measurement. Each outcome is a subscriber's February order count.

```python
from datetime import UTC, datetime

from increment.portfolio import (
    ImpactAssignment,
    ImpactCondition,
    ImpactOutcome,
    ImpactProtocol,
    measure_impact,
)

start = datetime(2025, 2, 1, tzinfo=UTC)
protocol = ImpactProtocol(
    protocol_id="feb-checkout-v1",
    estimand="bundle_itt",
    population="eligible subscribers",
    assignment_unit="subscriber",
    outcome="orders placed in February",
    outcome_unit="orders",
    registered_at=datetime(2025, 1, 15, tzinfo=UTC),
    window_start=start,
    window_end=datetime(2025, 3, 1, tzinfo=UTC),
    intervention=ImpactCondition(kind="bundle", name="checkout updates", version="1"),
    control=ImpactCondition(kind="holdout", name="February holdout", version="1"),
    allocation_scheme="independent",
    intervention_probability=0.5,
    no_interference=True,
    assignments=tuple(
        ImpactAssignment(
            unit_id=f"subscriber-{i}",
            group="control" if i < 3 else "intervention",
            assigned_at=start,
        )
        for i in range(6)
    ),
)
orders = [8, 10, 12, 10, 12, 14]
report = measure_impact(
    protocol,
    (
        ImpactOutcome(protocol_id=protocol.protocol_id, unit_id=f"subscriber-{i}", value=count)
        for i, count in enumerate(orders)
    ),
)
print(report.effect)
```

<!-- output -->
```text
2.0
```

The estimate is **2 more orders per assigned subscriber**, with an approximate 95% interval of −2.53 to 6.53 orders. The interval covers zero. It applies once at the declared horizon, not to monitoring the bundle continuously. `report.standard_error`, `report.lower` and `report.upper` use the same units as `report.effect`.

Read `report.assignment_integrity` alongside the estimate. If its `status`
is `failed`, investigate the original arm counts against the declared
allocation before treating the difference as causal. The report still shows
the same measured difference and interval. `not_rejected` means the check
found no mismatch, not that assignment was proved valid. `None` means no
check was recorded, as when missing outcomes prevent the analysis from running.

## A holdout or a total of launched experiments

A holdout measures what the program's changes did. The comparison was randomized,
so nothing is assumed about how the changes were chosen or whether they overlap.
Use it when you held out a group.

Without a holdout, a program's
[track record](track-record.md#what-the-launched-experiments-added-up-to) can add
up its launched experiments: `record.shipped_impact(exposure)` multiplies each
launched experiment's effect by the units that got its change, over the
experiments' own measurement window, and corrects for launching experiments with
good results. It assumes the launched changes add up without overlapping. On
simulated programs whose effects followed its model, its 95% range held the true
total 94% to 96% of the time; with 500 experiments and a few very large winners or
very lopsided effects, as little as 81%.

## Compare decision policies

If you assigned markets to policies, use `estimand="decision_policy_itt"`, `assignment_unit="market"` and two distinct `ImpactCondition(kind="ship_policy", ...)` versions. Supply one outcome per original market for the same window. For example, using orders per market gives every assigned market equal weight. It does not estimate the effect per user. If rollout in one market can change another market's outcome, this independent-unit analysis doesn't apply.

## If evidence is missing

Register the comparator, outcome definition and window before exposing any unit. Give each version its own `protocol_id`; measurements must name that ID. The function checks the supplied bindings, not whether assignments were actually random, the roster was complete, or spillover was absent.

- No recorded assignment to the comparator, or a missing outcome for any assigned unit: `status="not_identified"`. Recover the original assignments or complete the measurement. A known zero is a value; an unmeasured outcome is not.
- A matched comparison whose data cannot support the interval: `status="unavailable"`. Check `reason_code`. Do not reinterpret an unavailable effect as no impact.
- If no comparison was randomized, report [what actually launched](portfolio-decisions.md); don't add those experiments' individual percentage changes. This report does not extrapolate the observed difference to revenue, future periods, or return on investment.
