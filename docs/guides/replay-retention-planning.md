# Replay a retention plan on historical cohorts

Use a replay to check whether the retention power calculation and the fixed-horizon test agree under stated assumptions. The report separates the decision on one observed trial from two simulations. It does not predict future traffic, effects, or independence.

## Prepare two complete extracts

1. Seal a pilot extract, then a separate evaluation extract from an exposure period that starts after the pilot cutoff. Use the same roster and metric revisions and the same day boundary. Keep the original extract hashes; a newly sealed extract is not evidence that its rows were available at the original cutoff.
2. Include one row for every assigned unit, even if it never returned. Use the same opaque ID for a unit across extracts so reuse can be detected. Mark the pilot's designated control units as `control`. Use `()` for a known absence of returns and `None` for an unknown outcome. An unknown outcome is not a zero.
3. Choose the day band before looking at outcomes. `[7, 14)` asks whether a unit returned on any of days 7 through 13, no matter when it first returned. With January 15 as the last complete day, January 1 and 2 exposures are mature; January 3 is not. A timezone-aware exclusive cutoff of January 16 at the declared day boundary gives the same January 15 watermark. Only include return dates available by that watermark.

## Run the replay

The example below uses made-up rows. Use a fixed, independently randomized two-arm design with one assigned-outcome decision and no adjustment. The test is the same finite-sample binary risk-ratio test selected by `conversion_inference="finite_sample"` in a retention readout. Before examining the evaluation extract, choose its absolute arm sizes, the relative lift to model, the test direction and significance level, and the simulation seed and draw budget.

```python
from datetime import date, timedelta

from increment.workflows import (
    RetentionCohort,
    RetentionReplayPlan,
    RetentionUnit,
    replay_retention_plan,
)


def toy_cohort(name, exposure, n_control, x_control, n_treatment, x_treatment):
    rows = (
        RetentionUnit(
            f"{name}-{arm}-{i}",
            arm,
            exposure,
            (exposure + timedelta(days=7),) if i < returns else (),
        )
        for arm, n, returns in (
            ("control", n_control, x_control),
            ("treatment", n_treatment, x_treatment),
        )
        for i in range(n)
    )
    return RetentionCohort.seal(
        rows,
        cohort_id=name,
        exposure_start=exposure,
        exposure_end=exposure,
        watermark=exposure + timedelta(days=13),
        day_boundary="UTC",
        roster_revision="assigned-v1",
        metric_revision="retention-v1",
    )


pilot = toy_cohort("pilot", date(2025, 1, 1), 20, 8, 0, 0)
plan = RetentionReplayPlan(
    band=(7, 14),
    n_control=20,
    n_treatment=20,
    relative_lift=0.5,
    alternative="greater",
    alpha=0.05,
    seed=532,
)
evaluation = toy_cohort("evaluation", date(2025, 2, 1), 20, 8, 20, 12)
report = replay_retention_plan(pilot, evaluation, plan=plan)

print(report.observed.relative_lift)  # 0.5: 12/20 versus 8/20
print(report.achieved.power, report.bernoulli_alternative.rejection_interval)
print(report.alternative_power_agrees, report.availability_passes)
```

Keep the report, not the protected inputs. The report includes each extract's hash, revisions, exposure dates, last complete day and per-arm counts. The workflow detects changes to a roster against its supplied seal; you still need to check that the source roster was complete and approved. It refuses duplicates, reused units, mismatched revisions and post-cutoff returns. Missing or immature outcomes are counted and make the affected replay unavailable; the workflow does not test a smaller roster in their place.

## Read the three results separately

- **`observed`** is the test applied once to the sealed evaluation trial at its actual assigned counts. An unavailable decision is not a non-rejection.
  Set `n_control` and `n_treatment` from assignment before reading outcomes.
  With two nonempty arms and complete, mature outcomes, a mismatch in either
  arm gives `retention_replay.counts_do_not_match_plan`. Immature outcomes
  take precedence, then unknown outcomes; an empty arm fails the binomial count
  check. Never drop assigned units to force a match.
- **`sharp_null`** keeps every mature evaluation outcome fixed and randomly assigns units to the two arms at the declared sizes. This represents no effect on any unit. The original arms do not determine the simulated assignments.
- **`bernoulli_alternative`** draws outcomes independently at the pilot control rate `p0` and the treatment rate `p0 * (1 + relative_lift)`. A treatment rate above one is refused, not clipped. At a zero pilot control rate the report still shows the observed decision and the reallocation simulation, but no modeled relative power.

Unknown or immature outcomes in the evaluation trial leave its decision and
reallocation unavailable, but do not prevent planning from a complete pilot
control arm. Missing pilot control outcomes leave planning and the alternative
simulation unavailable. Pilot treatment outcomes are not used for either.

`required` gives the native solver's sample size at the target power. If the
solver cannot resolve the required size, `required` is `None` and
`unavailable_reasons` includes `power.binomial_probability_unresolved`. The
observed decision, power at the declared counts and both simulations remain
available when their inputs are complete.

`achieved` gives the native power at the declared evaluation counts. Compare
it with the simulated alternative interval, not with the original decision or
the fixed-outcome reallocation. For an exact power result, that interval must
fit within the prespecified tolerance around the reported power. For a lower
bound, only the interval's lower end is checked against that bound minus the
tolerance.

Each simulated rate uses all scheduled draws. Unavailable draws count in the denominator but not as rejections. `availability_passes` separately checks the upper confidence limits for the two unavailable rates against `max_unavailable_rate`. The report gives Monte Carlo standard errors for rejection rates and exact binomial intervals with a shared error budget for the four rates. A failed comparison can mean the simulation is too imprecise to tell. A passing comparison checks agreement under the modeled conditions, not whether an upcoming experiment will achieve that power.
