# Combine independent replications

Combine repeated tests of the same change when they measured the same outcome
at the same horizon on independently assigned groups. Register every eligible
experiment before reading results. A null result or a loss belongs in the list
just as much as a win.

Choose the question before combining the results:

| Question | `model` | What the estimate represents |
|---|---|---|
| What effect do these settings share? | `common` | A shared effect. More precise experiments get more weight. |
| What is the average effect across comparable settings? | `exchangeable` | The average across settings whose true effects may vary. Each experiment gets equal weight. |

Neither answer is a traffic-weighted rollout effect. A test for differences
between the studies does not choose the model for you.

## Register the comparisons, then save the results

This example repeats a checkout change in three separate markets. Use a real
experiment ID, not the dataframe builder's default `frame` ID. The protocol
reference identifies the design and intended final readout in your own records;
no catalog service is required.

```python
import polars as pl

from increment import MetricSpec, Randomized, from_frame, run
from increment.errors import CapabilityError
from increment.results import AnalysisEnvelope
from increment.synthesis import Member, Replication, ReplicationSet, SynthesisResult
from increment.synthesis import capture, synthesize

members = tuple(
    Member(
        experiment_id=f"checkout-{market}",
        metric="revenue",
        treatment="new",
        control="current",
        setting=market,
        independence_group=market,
        protocol_id=f"checkout/{market}/28-day-v1",
        intervention="new checkout v1",
        comparator="current checkout v1",
        metric_definition="28-day revenue per assigned account, v1",
        metric_unit="USD per account",
        observation_window="first 28 days after assignment",
        randomization_unit="account",
        fixed_terminal=True,
        independent_units=True,
        untransformed=True,
        finite_variance=True,
        positive_ratio_scale=True,
        planned_n_control=200,
        planned_n_treat=200,
    )
    for market in ("north", "south", "west")
)
roster = ReplicationSet(
    members=members,
    model="exchangeable",
    scale="difference",
    target_settings="markets eligible for this checkout change",
    selection="outcome_independent",
    setting_effects="approximately_normal",
    setting_effects_rationale="similar market conditions with no distinct groups of effects",
    new_setting_independent_draw=True,
)

design = Randomized(
    control_group="current",
    allocation={"current": 0.5, "new": 0.5},
    allocation_scheme="independent",
)
records = []
for member, effect in zip(members, (1.0, 0.0, -2.0), strict=True):
    observed = pl.DataFrame(
        {
            "account": [f"{member.setting}-{i}" for i in range(400)],
            "arm": ["current"] * 200 + ["new"] * 200,
            "revenue": [10.0 + i % 4 + (effect if i >= 200 else 0) for i in range(400)],
        }
    )
    experiment, reader = from_frame(
        observed,
        shape="summary",
        unit="account",
        group="arm",
        experiment_id=member.experiment_id,
        design=design,
        metrics=[MetricSpec(name="revenue", type="mean")],
    )
    terminal = run(experiment, reader)
    archived = AnalysisEnvelope.from_arrow(terminal.envelope.to_arrow())
    records.append(capture(member, archived, scale=roster.scale))

result = synthesize(roster, records)
assert result.mean.point is not None and abs(result.mean.point + 1 / 3) < 1e-12
omitting_west = next(study for study in result.studies if study.experiment_id == "checkout-west")
assert omitting_west.omission_point == 0.5
assert result.mean.lower is not None and result.prediction.lower is not None
assert result.prediction.lower < result.mean.lower

saved_records = [record.to_json() for record in records]
replayed = synthesize(roster, [Replication.from_json(row) for row in saved_records])
assert replayed == SynthesisResult.from_json(result.to_json())

without_new_setting = roster.model_copy(update={"new_setting_independent_draw": False})
without_prediction = synthesize(without_new_setting, records)
assert without_prediction.mean.point == result.mean.point
assert without_prediction.prediction.lower is None

overlap = members[1].model_copy(update={"independence_group": members[0].independence_group})
overlapping_roster = roster.model_copy(update={"members": (members[0], overlap, members[2])})
try:
    synthesize(overlapping_roster, records)
except CapabilityError as error:
    assert error.code == "synthesis.dependent"
else:
    raise AssertionError("Experiments sharing a group must not be combined")
```

Leaving `dependence` at its default `"independent"` states that the
experiments share no assigned units or controls. Give experiments that share
either the same `independence_group`: synthesis refuses a shared group
(`synthesis.dependent`) but cannot detect sharing that was not recorded.
`inclusion_rule`, `independence_basis` and `model_rationale` are optional
notes saved with the set for reviewers.

The mean is about −$0.33 per account. Leaving out the loss in the west moves
it to +$0.50. That change shows how much the conclusion depends on the west
experiment; it is not a reason to remove it.

The **confidence interval** describes uncertainty about the mean across
comparable settings. The **prediction interval** asks how much the **true
effect** might differ in one new, independently drawn setting. It does not
predict the sampling noise of that experiment's future estimate. Here the
mean interval is about `[−$4.13, +$3.46]`; the wider new-effect interval is
about `[−$25.18, +$24.51]`. Removing the assumption about the new setting
withholds prediction without changing the mean.

See [reuse saved experiments](reuse-experiment-history.md) to use the same original runs for other history analyses.

## Read the reasons before drawing a conclusion

`result.cautions` groups experiments by saved metric hash when the hashes differ.
It does not change estimates or intervals. An empty tuple means no difference
was detected among the available hashes. A rename can flag an unchanged
outcome; switching a frame column from gross to net revenue can go undetected.
Check the source columns, missing-value policies, filters and windows either way.
See [what Increment checks and what you declare](reuse-experiment-history.md#what-increment-checks-and-what-you-declare) before pooling the estimates.

- `difference` combines additive effects in the metric's units. `log_ratio`
  combines log ratios of two positive arm means on an ordinary mean metric.
  Its `display_point` is the resulting ratio minus one, not an arithmetic
  average of experiment-level percentage lifts. A ratio *metric* such as
  revenue per order is a different analysis.
- If a registered experiment has no archived final result, use
  `Replication.missing(member, scale=roster.scale, reason="terminal_not_saved")`.
  The result retains that slot and withholds the combined estimate rather than
  silently dropping it. A detected assignment imbalance also withholds the
  combined estimate. An unchecked assignment can leave a descriptive point,
  but does not establish that assignments were sound.
- A retained estimate based only on units with observed outcomes cannot stand
  for all assigned units. When the analyzed counts differ from the assigned
  counts, synthesis keeps that experiment in the roster but withholds the
  combined estimate. If an older saved summary pooled such a study, reload the
  original study records and run synthesis again.
- Do not combine repeated looks or experiments sharing a control group. Use
  one final, unadjusted comparison per independent experiment. A prior on an
  eligible readout does not replace the original sampling estimate.
- Approximate intervals require 2–30 independent experiments, at least 200
  planned and observed independent units in each arm, checks that did not
  detect assignment imbalance, and the stated outcome assumptions. For an
  exchangeable mean interval, the true effects across settings must be
  approximately Normal on the scale you choose; without that declaration
  the mean remains descriptive. The additive common-effect interval is
  withheld after failing [qualification](../reference/validation-evidence.md#ev-replication-synthesis);
  the additive common estimate is still available.
