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
between the studies does not choose the model for you. To summarize a program's
experiments, with the chance that the next one increases the metric, its win
count and the experiments left out, use its [track record](track-record.md).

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

`setting_effects` and `new_setting_independent_draw` state what an
exchangeable set assumes. Left out, the set still gets both intervals,
assuming the true effects vary between settings roughly like a Normal
distribution and a new setting is like a random draw from these, and
`result.cautions` names each assumption an interval relies on
(`synthesis.assumptions_defaulted`, with `assumptions`). Both the
combined-effect and new-setting intervals rely on roughly Normal setting
effects. The combined-effect interval can cover well under 95% at small or
moderate numbers of experiments when a few settings account for most of the
effect. In a descriptive check, not a general guarantee, sparse-positive
effects gave 73.4% coverage at 10 experiments and 79.3% at 30; symmetric
sparse effects gave 90.3% coverage for the new-setting interval at 1,000
([evidence](../reference/validation-evidence.md#ev-replication-synthesis-large-k)).
A learned prior is separate: it needs an explicit
`new_setting_independent_draw=True` and checks its new-setting prediction on
holdout experiments; it does not use the combined-effect interval. Pass
`setting_effects="unspecified"` or `new_setting_independent_draw=False` when
an assumption does not hold; that withholds the intervals that need it.

`result.heterogeneity` also reports **I²**; the section
[See every experiment next to the combined effect](#see-every-experiment-next-to-the-combined-effect)
says how to read it and when it is withheld.

See [reuse saved experiments](reuse-experiment-history.md) to use the same original runs for other history analyses.

### Combine CUPED estimates

When an experiment's decision used CUPED, declare that method on its member
with `Member(..., method=cuped)`, using the same `Method` the experiment's metric
used. This example repeats the three markets with CUPED on each account's
revenue before the test:

```python
from increment import CupedCovariate, Method
from increment.errors import InvalidRequestError

cuped = Method.cuped(covariates=CupedCovariate(name="pre_revenue", kind="continuous"))
cuped_members = tuple(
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
        method=cuped,
    )
    for market in ("north", "south", "west")
)
cuped_roster = roster.model_copy(update={"members": cuped_members})

cuped_envelopes = []
for member, effect in zip(cuped_members, (1.0, 0.0, -2.0), strict=True):
    pre_revenue = [8.0 + i % 5 for i in range(400)]
    observed = pl.DataFrame(
        {
            "account": [f"{member.setting}-{i}" for i in range(400)],
            "arm": ["current"] * 200 + ["new"] * 200,
            "pre_revenue": pre_revenue,
            "revenue": [x + i % 4 + (effect if i >= 200 else 0) for i, x in enumerate(pre_revenue)],
        }
    )
    experiment, reader = from_frame(
        observed,
        shape="summary",
        unit="account",
        group="arm",
        experiment_id=member.experiment_id,
        design=design,
        metrics=[MetricSpec(name="revenue", type="mean", decision_method=cuped)],
    )
    cuped_envelopes.append(run(experiment, reader).envelope)

cuped_records = [
    capture(member, envelope, scale=cuped_roster.scale)
    for member, envelope in zip(cuped_members, cuped_envelopes, strict=True)
]
cuped_result = synthesize(cuped_roster, cuped_records)
assert cuped_result.mean.point is not None and abs(cuped_result.mean.point + 1 / 3) < 1e-9
assert cuped_result.qualification_version == "replication_v5"
assert cuped_result.mean.lower is not None and cuped_result.prediction.lower is not None

try:
    capture(members[0], cuped_envelopes[0], scale=roster.scale)
except InvalidRequestError as error:
    assert error.code == "synthesis.target_mismatch"
else:
    raise AssertionError("An unadjusted member must not take a CUPED estimate")
```

The combined point is the same −$0.33 per account. Both intervals are offered:
a set with a CUPED estimate is checked against the intervals qualified for
CUPED estimates, recorded as `qualification_version="replication_v5"` (see the
conditions [below](#read-the-reasons-before-drawing-a-conclusion)). The member
declared unadjusted refuses the CUPED run, because that run has no unadjusted
estimate; the run would need `Method.unadjusted()` as a sensitivity method.

An archive declares each experiment's method for you:
`ExperimentArchive.register(experiment, ...)` reads it from the experiment, and
`register(..., methods=...)` declares it for an experiment registered by ID before
it exists (see [results in a store](#combine-cuped-estimates-from-an-archive)).
Without an archive, `Member(..., method=...)` combines CUPED estimates as above.

## Read the reasons before drawing a conclusion

`result.cautions` groups experiments by saved metric hash when the hashes differ
(`synthesis.metric_definitions_differ`). It does not change estimates or
intervals. Without that caution, no difference was detected among the
available hashes. A rename can flag an unchanged
outcome; switching a frame column from gross to net revenue can go undetected.
Check the source columns, missing-value policies, filters and windows either way.
See [what Increment checks and what you declare](reuse-experiment-history.md#what-increment-checks-and-what-you-declare) before pooling the estimates.

`result.cautions` names the experiments whose assignment was not checked
(`synthesis.assignment_not_checked`, with `experiment_ids`): a run without a
declared allocation, or a [summary table](#combine-from-a-summary-table) row
without planned counts. Their intervals are kept, but an imbalance between arms
would go unnoticed. For a table row, register the planned counts or pass
`combine(..., planned_split=...)`; for a saved run, declare the design's
allocation and run it again.

When the result has an interval, `result.cautions` also names each CUPED
experiment whose covariate fills missing pre-period values (`missing="zero"` or
`"impute"`), with `synthesis.covariate_fill_share_unmeasured`. The intervals
were checked with 30% of units filled (its `measured_share`), and a saved
result does not record how many units each experiment filled.

- `difference` combines additive effects in the metric's units. `percent`
  combines log ratios of two positive arm means on an ordinary mean or
  conversion metric.
  Its `display_point` is the resulting ratio minus one, not an arithmetic
  average of experiment-level percentage lifts. A ratio *metric* such as
  revenue per order is a different analysis.
- A group's average is a noisy estimate, and the log of a noisy average runs
  low by about half its relative variance: the variance of the average divided
  by the average squared. A lift therefore leans toward the group with the
  noisier average, most with small or very uneven groups. Before combining,
  each unadjusted lift is moved by half the difference between its groups'
  relative variances (Lajeunesse 2015). A run keeps no group variances, so they
  are recovered from its saved standard errors and group averages; a summary
  table row and a run checked as it ran give them directly. The record keeps
  them as `relative_variances`, and its `y` stays the run's own estimate, so
  each experiment row matches its readout while the combined rows use the
  corrected lifts. A CUPED lift is combined as estimated.
- Very skewed outcomes leave a small bias after that correction, and the bias
  does not shrink as experiments are added while the combined interval does.
  The set's own lifts and relative variances measure how large it is against
  the interval's standard error. Up to 5% of it, the interval is shown. From 5%
  to 15%, it is shown with the caution `synthesis.percent_skew`
  (`leftover_bias`, the measured share). Past 15%, `mean.interval_reason` is
  `synthesis.interval_not_qualified` with reason `percent_skew_too_large` and
  the combined estimate stays; combine on `scale="difference"` for an
  interval. CUPED records keep no relative variances, so in a set with CUPED
  experiments only the unadjusted ones count, by their share of the set. On
  simulated sets of 10 to 1,000 experiments, shown intervals covered about 95%.
  The rule was met up to 1,000 experiments in two of three runs; at 1,000, with
  heavy-tailed outcomes and uneven groups, a caution can be missing slightly
  more often than the rule asks (94% flagged against 95%)
  ([validation](../reference/validation-evidence.md#ev-percent-scale)).
- If a registered experiment has no archived final result, use
  `Replication.missing(member, scale=roster.scale, reason="terminal_not_saved")`.
  The result retains that slot and withholds the combined estimate rather than
  silently dropping it.
- An experiment whose assignment check found an imbalance between arms
  withholds the combined intervals; the point, spread, weights and
  leave-one-out estimates stay, and `result.qualifications` names it with
  reason `assignment_check_failed`. To combine without it, leave it out with
  `combine(..., experiments=[...])` and say why in `inclusion_rule`, or, when
  it has no run on record, `exclude` it.
- A retained estimate based only on units with observed outcomes cannot stand
  for all assigned units. When the analyzed counts differ from the assigned
  counts, synthesis keeps that experiment in the roster but withholds the
  combined estimate. If an older saved summary pooled such a study, reload the
  original study records and run synthesis again. An experiment checked as it
  ran, and one read at one fixed look whose registered metric leaves an open
  window as the only gap, are the exceptions, below.
- Do not combine experiments sharing a control group. Use one final comparison
  per independent experiment: its unadjusted estimate, or its CUPED estimate
  when the member declares CUPED, as
  [below](#which-estimate-each-experiment-contributes). A prior on an eligible
  readout does not replace the original sampling estimate.
- An experiment checked as it ran with sequential inference contributes the
  ordinary estimate at its last look, computed from the arm totals the run
  saved: a mean or conversion, unadjusted or with scalar CUPED, of the assigned
  population. One stopped after a good result reads higher than its true effect,
  so the result names these experiments in the caution `synthesis.monitored`
  (`experiment_ids`). A summary-table row with `stopped_early=True` is named the
  same way, and so is a recorded run used in its place; both are treated as
  checked as they ran in the next point.
- When such an experiment stops, units assigned near the end may not have
  finished their measurement window, and the saved run cannot tell them from
  units whose outcome is missing. It contributes the units it analyzed, and the
  caution `synthesis.unfinished_units` gives each arm's assigned and analyzed
  counts (`experiments`: `experiment_id`, `assigned`, `analyzed`), so you can see
  whether one arm lost a larger share. It is withheld when an arm analyzed more
  units than were assigned, or when the estimate covers only units with an
  observed outcome, as one with `missing="skip"` on a summary table does.
- An experiment read at one fixed look is treated the same way when it was
  registered with `register(experiment)`, its run reads the metric with the
  registered measurement window and aggregation, and that aggregation gives
  every unit a value once its window ends, as a conversion and every aggregation
  except `avg_event` do; a value skipped with `missing="skip"` leaves the unit
  in. Options passed to `run`, such as `metrics=[...]`, do not matter. Otherwise,
  the units without an outcome could be missing for another reason, so the
  combined estimate is withheld with `synthesis.incomplete_assigned_outcomes`.
- A conversion contributes its difference in conversion rates with the Welch
  standard error, as a mean does. On the percent scale, it contributes the log
  ratio of its conversion rates and that ratio's standard error, computed from
  its counts as for a mean, whether it was read at one fixed look or checked as
  it ran. A group with no conversions has no log ratio, so the experiment is
  recorded as unavailable with reason `nonpositive_arm_mean`.
- Approximate intervals require at least 2 independent experiments, at least
  200 observed independent units in each arm, no assignment check that found
  an imbalance, and the stated outcome assumptions. For an exchangeable mean
  interval, the true effects across settings must be approximately Normal on
  the scale you choose; `setting_effects="unspecified"` keeps the mean
  descriptive.
  The common-effect interval is withheld on both scales: on the difference
  scale it failed [qualification](../reference/validation-evidence.md#ev-replication-synthesis),
  and on the percent scale it can undercover for skewed metrics with unequal
  arms. The common estimate is still available; combine with
  `model="exchangeable"` for an interval.
- No set has a limit on the number of experiments. Intervals were checked up to
  1,000 experiments: on the difference scale without CUPED
  ([large sets](../reference/validation-evidence.md#ev-replication-synthesis-large-k)),
  on the percent scale and with CUPED estimates at equal groups
  ([percent scale](../reference/validation-evidence.md#ev-percent-scale) and
  [track record](../reference/validation-evidence.md#ev-program-track-record)).
  A larger set keeps them with the caution
  `synthesis.study_count_beyond_measured` (`k`, `k_measured`). The new-setting
  interval still relies on roughly Normal setting effects, and a bias shared by
  experiments does not shrink as more experiments are added.
- A set that includes a CUPED estimate keeps its combined point, spread,
  weights and leave-one-out estimates, and gets the exchangeable mean and
  new-effect intervals on both scales, which were
  [qualified with CUPED estimates](../reference/validation-evidence.md#ev-replication-synthesis-cuped).
  Its common-effect interval is withheld on both scales, as for any set:
  `interval_reason` is `synthesis.interval_not_qualified` with reason
  `estimated_se_not_qualified`. Each CUPED experiment must also have equal
  registered planned counts and no covariate imbalance warning
  (`estimation.cuped.covariate_imbalance`); any covariate missing-value
  policy (`refuse`, `zero` or `impute`) qualifies.
  `result.qualifications` names each CUPED experiment that falls short, with
  reason `allocation_not_qualified` or `covariate_imbalance`, and the intervals
  then stay withheld as `member_checks_not_met`. An imbalance warning means
  the covariate differs between arms more than chance allows: check how it was
  built in each arm and how units were assigned. See the
  [measured range](../limitations.md#combined-intervals-with-cuped-estimates-are-measured-in-a-narrow-range).

### Which estimate each experiment contributes

Each member declares the estimate its experiment contributes, before results
are read. Leave `method` out, or pass `Method.unadjusted()`, for the unadjusted
estimate; pass the experiment's scalar CUPED method with one named covariate for
its CUPED estimate. Any other method, including `Method.cuped()` without a
covariate, refuses `synthesis.unsupported_evidence` when the member is built.
A set may mix CUPED and unadjusted experiments: both estimate the same effect,
and CUPED experiments are more precise, so a `common` model gives them more weight.

Name the covariate as the experiment's run did: the column on dataframes, the
property name or the `CupedCovariateBinding` the experiment declares on
definitions and unit-day artifacts, and the covariate name a moments file
records. A bare name does not match a run that read an alias binding, because
the binding is part of what the run recorded. A covariate the run did not name
cannot be checked: the implicit `n_pre_periods` total (bind the pre-period
measure with `missing="zero"` instead), and a moments file exported with one
scalar CUPED method per metric, which does not yet record the covariate's name
(combine from the data it was exported from). CUPED runs saved before this
release must be rerun before their estimates can be combined; their refusal's
reason is `recorded_before_cuped_hash_format`.

| Member declares | The run's estimates for the metric | `capture` takes |
|---|---|---|
| Unadjusted | An unadjusted decision estimate | That estimate |
| Unadjusted | A CUPED decision and an unadjusted sensitivity estimate | The unadjusted sensitivity estimate |
| Unadjusted | A CUPED decision and no unadjusted estimate | Refuses `synthesis.target_mismatch` |
| Unadjusted | Another adjusted decision, such as multicovariate CUPED, and an unadjusted sensitivity estimate | Refuses `synthesis.target_mismatch` |
| CUPED | A CUPED decision on the declared covariate | That estimate |
| CUPED | A CUPED decision on another covariate, missing-value policy or binding, on a covariate the run did not name, or saved before this release | Refuses `synthesis.target_mismatch` |
| CUPED | An unadjusted decision, with or without a CUPED sensitivity estimate | Refuses `synthesis.target_mismatch` |
| CUPED | The declared CUPED estimate is unavailable, for example because the covariate does not vary | Records it as unavailable, and the combined estimate is withheld; no other estimate replaces it |
| Either | No estimate for this experiment, metric and treatment | Refuses `synthesis.identity_conflict` |
| Either | No estimate is a whole-window mean or conversion comparison (ratio metrics, clustered estimates, outcomes capped at a percentile, triggered and segment estimates, multicovariate CUPED) | Refuses `synthesis.unsupported_evidence` |
| Either | More than one estimate matches the declaration | Refuses `synthesis.identity_conflict` |

Each of these refusals names the experiment, the metric, the declared method,
the run's decision method and a `reason`, and its message gives the route:

- `synthesis.target_mismatch`: rerun with the declared method bound to the
  metric, or, for an unadjusted declaration, add `Method.unadjusted()` as a
  sensitivity method. For `covariate_not_named`, name the covariate as above
  ([the YAML before and after](cuped.md#combining-cuped-results-across-experiments)),
  or, for an unadjusted declaration, add `Method.unadjusted()` as a sensitivity
  method; for `recorded_before_cuped_hash_format`, rerun with this release.
- `synthesis.unsupported_evidence`: declare `Method.unadjusted()` or CUPED with a
  named covariate. A ratio metric, a clustered analysis, or an outcome capped at
  a percentile cannot be combined: where the metric is a mean or a conversion,
  rerun it without them and declare that method; otherwise leave the metric out
  of the synthesis. A cap at a fixed value can be combined, as below. A learned
  prior takes only uncapped means.
- `synthesis.identity_conflict`: capture from a run of this experiment that
  analyzed this metric for this treatment, or keep one method that matches the
  declaration in the run.

### Outcomes capped at a fixed value

A mean whose outcome is capped at values fixed in advance,
`Winsorization(upper_value=...)` with or without `lower_value=...`, combines
like any mean: its estimate is the mean of the capped outcome, unadjusted or with
scalar CUPED (only the outcome is capped, not the covariate), read once or checked
as it ran. The caps are part of what is averaged, so experiments capped at
different values, or capped and not capped, refuse `synthesis.target_mismatch`
with each experiment's caps in the context's `caps` (experiment ID, lower,
upper). A summary-table row records no cap and counts as not capped. A cap at a
percentile is computed from the run's own data and refuses
`synthesis.unsupported_evidence`; cap at a fixed value instead.

## Results in a store

An experiment archive records the facts a program's experiments share once, and
each experiment once, in one file you commit with your analysis code. It holds
declarations, run references and final decisions, no measured outcomes; final
decisions are declarations. Register each experiment before reading its results;
save each run to a results store and add it to the archive.

```python
from datetime import UTC, datetime

from increment.portfolio import ArchivedMetric, ExperimentArchive
from increment.store import ParquetResultsStore

store = ParquetResultsStore("runs")
archive = ExperimentArchive.create("archive.json")
archive.add_program(
    "checkout-v1",
    intervention_class="checkout",
    intervention="new checkout v1",
    comparator="current checkout v1",
    population="markets eligible for this checkout change",
    observation_window="first 28 days after assignment",
    randomization_unit="account",
    control="current",
    treatment="new",
    one_fixed_look=True,
    independent_units=True,
    metrics={
        "revenue": ArchivedMetric(
            "28-day revenue per assigned account, v1",
            "USD per account",
            untransformed=True,
            finite_variance=True,
            positive_ratio_scale=True,
        )
    },
)
for market in ("north", "south", "west"):
    archive.register(
        f"checkout-{market}",
        program="checkout-v1",
        setting=market,
        independence_group=market,
        protocol_id=f"checkout/{market}/28-day-v1",
        registered_at=datetime(2026, 1, 5, tzinfo=UTC),
        planned_control=200,
        planned_treatment=200,
    )
archive.save()

for market, effect in zip(("north", "south", "west"), (1.0, 0.0, -2.0), strict=True):
    observed = pl.DataFrame(
        {
            "account": [f"{market}-{i}" for i in range(400)],
            "arm": ["current"] * 200 + ["new"] * 200,
            "revenue": [10.0 + i % 4 + (effect if i >= 200 else 0) for i in range(400)],
        }
    )
    experiment, reader = from_frame(
        observed,
        shape="summary",
        unit="account",
        group="arm",
        experiment_id=f"checkout-{market}",
        design=design,
        metrics=[MetricSpec(name="revenue", type="mean")],
    )
    result = run(experiment, reader, results_store=store)
    archive.add_run(store, result.run)
archive.save()

combined = archive.combine(
    "checkout-v1",
    store=store,
    model="exchangeable",
    scale="difference",
    selection="outcome_independent",
    setting_effects="approximately_normal",
    setting_effects_rationale="similar market conditions with no distinct groups of effects",
    new_setting_independent_draw=True,
)
assert combined.mean.point is not None and abs(combined.mean.point + 1 / 3) < 1e-12
```

Each experiment's arms default to the program's; pass `control=` and `treatment=`
to `register` when one experiment used other labels. Give experiments that share
assigned units or controls the same `independence_group`. `registered_at` is the
date you registered the experiment; the archive never takes it from the clock.

An experiment built from definitions exists before any result is read, so you
can register the experiment itself. Its ID and the arms it declares come from
the experiment, checked against the program; build it, register it, save the
archive, then run:

<!-- skip: next "requires a warehouse connection and checkout definitions" -->

```python
from increment import from_definitions

experiment, reader = from_definitions("definitions", con, experiment_name="checkout-east")
archive.register(
    experiment,
    program="checkout-v1",
    setting="east",
    independence_group="east",
    protocol_id="checkout/east/28-day-v1",
    registered_at=datetime(2026, 1, 5, tzinfo=UTC),
)
archive.save()
result = run(experiment, reader, results_store=store)
archive.add_run(store, result.run)
archive.save()
```

The dataframe and moments builders take the outcome data itself, so register
those experiments by ID when you plan them and add each run with `add_run`
later. A switchback, encouragement or observational experiment registers, but
synthesis refuses its run; see
[which entry points synthesis supports](../reference/capabilities-by-entry-point.md#capability-ingresses-independent-replication-synthesis).
Registering every planned experiment by ID up front is what lets the archive
notice one that never reports. Arms read from an experiment stay with it, while
arms an ID registration inherits from the program follow a correction to the
program. To register many experiments by ID at once, such as a registry's
catalog of past experiments, pass a table with one row per experiment to
`register_frame`; see
[bring existing saved runs into an archive](reuse-experiment-history.md#bring-existing-saved-runs-into-an-archive).
Include each plan's `planned_control` and `planned_treatment` counts: a
summary-table row's assignment is checked against them, and a CUPED
experiment's interval needs them equal.

**Which path to use.** `combine` is the path for runs in a store, a
[summary table](#combine-from-a-summary-table), or both. It builds the
program's set, refuses the set's own hazards before reading any run (a selection
other than `outcome_independent`, two experiments sharing an
`independence_group`, a program that is not one final look on independent
units, a transformed metric, or an experiment excluded after its result was
seen), then reads the recorded runs and returns the `SynthesisResult`. `metric`
defaults to the program's only metric;
pass `metric=` when it declares several. An experiment whose design synthesis
cannot use, such as a switchback, encouragement or observational experiment, is
refused only when its run is read, because the archive does not record a design;
see [which entry points synthesis supports](../reference/capabilities-by-entry-point.md#capability-ingresses-independent-replication-synthesis).
`replication_set` builds and inspects the set before any run exists, or builds
the set for records you `capture` in memory; `records` is the lower-level read of
the archive's runs for a set; `synthesize` combines a set with records from any
source.

`selection` is written out because it is your claim, which the archive cannot
check, that the experiments were chosen without looking at results; `combine`
accepts only `"outcome_independent"`. `dependence` is not: each experiment's
required `independence_group` states it, and `combine` refuses two experiments
that share one before reading any run. `replication_set` keeps every value of
both, for building and inspecting a set.

Choose `scale` before reading results. With `model="common"`, either scale
keeps the estimate but withholds its interval, with reason
`interval_not_qualified` (`estimated_se_not_qualified`); combine with
`model="exchangeable"` for an interval.

To compare a result with another tool, these are the constructions, for k
experiments. The common effect is the inverse-variance weighted mean with a
normal 95% interval. The exchangeable mean weights each experiment equally; its
95% interval is the mean plus or minus the Student-t 0.975 quantile on k − 1
degrees of freedom times the larger of the mean's empirical standard error (the
standard deviation of the k estimates divided by √k) and √(Σ se²)/k, so the
interval is never narrower than sampling noise alone implies. τ² is the
Paule–Mandel estimate, the τ² at which Cochran's Q equals its degrees of
freedom. The range for a new setting profiles Q over τ² and splits its error
between τ² and the mean (Bonferroni). The oracle checks behind
[EV-REPLICATION-SYNTHESIS](../reference/validation-evidence.md#ev-replication-synthesis)
compare the common and exchangeable means, intervals and τ² with R.

The lower-level route is three calls: `replication_set` builds one member per
registered experiment, and is the same before and after runs are added;
`records(store, replications)` reads each recorded run from the store; and
`synthesize(replications, records)` combines them. It reads every run before
`synthesize` refuses a hazard of the set itself.

Either way, an experiment without a run stays in the set as missing, with reason
`run_not_added`, and the combined estimate is withheld until you add its run
with `add_run`. For an experiment that will never run (canceled before launch,
or registered by mistake), record that once and save:
`archive.exclude("checkout-west", reason="canceled before launch", at=excluded_at)`,
where `excluded_at` is a timezone-aware datetime such as
`datetime(2026, 2, 1, tzinfo=UTC)`. Every later replication set and evidence
corpus leaves it out, and each set's `inclusion_rule` ends with
`Excluded: checkout-west (canceled before launch, excluded 2026-02-01)`, after
any rule you pass. An experiment with a recorded run must have it removed first,
and `at` cannot precede the registration or that removal. If a run was ever
removed, its result was already seen: the text also names that run and when it
was removed, and the program's experiments can no longer be combined; its sets
and corpus must declare `selection="outcome_selected"`, which `synthesize`
refuses. To keep the claim that selection did not depend on results, rerun such
an experiment and add the rerun's run to it instead of excluding it. An
exclusion cannot be undone.

To analyze a subset for a stated reason, list its experiments in
`combine(..., experiments=[...])` or `replication_set(..., experiments=[...])`
and say why the others are left out in `inclusion_rule`.

The [Combining repeated experiments notebook](../examples/replication_synthesis.md)
runs this workflow for six countries and plots each country's result next to
the combined effect and the range for a new country.

Paired captures, used by the [evidence corpus](reuse-experiment-history.md), are
added with `archive.add_run(store, paired.save(store).run, paired=paired)` and
kept in the archive's `paired_dir`, `paired/` beside `archive.json` by default.
Those files hold per-arm outcome summaries and are the only copy: keep them under
the same access controls and backups as your outcomes, and out of version control
by adding `paired/` to `.gitignore`. Synthesis never reads them.

### Combine CUPED estimates from an archive

When the experiment object exists before results are read, as a definitions
experiment does or a dataframe experiment built before you run it, register the
experiment itself: the archive reads each metric's decision method from it, so the
method is declared once, in the experiment. Bind CUPED per metric with
`MetricSpec(decision_method=...)`. This example repeats the CUPED markets above
through an archive:

```python
cuped_archive = ExperimentArchive.create("cuped-archive.json")
cuped_archive.add_program(
    "checkout-cuped-v1",
    intervention_class="checkout",
    intervention="new checkout v1",
    comparator="current checkout v1",
    population="markets eligible for this checkout change",
    observation_window="first 28 days after assignment",
    randomization_unit="account",
    control="current",
    treatment="new",
    one_fixed_look=True,
    independent_units=True,
    metrics={
        "revenue": ArchivedMetric(
            "28-day revenue per assigned account, v1",
            "USD per account",
            untransformed=True,
            finite_variance=True,
            positive_ratio_scale=True,
        )
    },
)
for market, effect in zip(("north", "south", "west"), (1.0, 0.0, -2.0), strict=True):
    pre_revenue = [8.0 + i % 5 for i in range(400)]
    observed = pl.DataFrame(
        {
            "account": [f"{market}-{i}" for i in range(400)],
            "arm": ["current"] * 200 + ["new"] * 200,
            "pre_revenue": pre_revenue,
            "revenue": [x + i % 4 + (effect if i >= 200 else 0) for i, x in enumerate(pre_revenue)],
        }
    )
    experiment, reader = from_frame(
        observed,
        shape="summary",
        unit="account",
        group="arm",
        experiment_id=f"checkout-cuped-{market}",
        design=design,
        metrics=[MetricSpec(name="revenue", type="mean", decision_method=cuped)],
    )
    cuped_archive.register(
        experiment,
        program="checkout-cuped-v1",
        setting=market,
        independence_group=market,
        protocol_id=f"checkout/{market}/28-day-cuped-v1",
        registered_at=datetime(2026, 1, 5, tzinfo=UTC),
        planned_control=200,
        planned_treatment=200,
    )
    result = run(experiment, reader, results_store=store)
    cuped_archive.add_run(store, result.run)
cuped_archive.save()

cuped_combined = cuped_archive.combine(
    "checkout-cuped-v1",
    store=store,
    model="exchangeable",
    scale="difference",
    selection="outcome_independent",
    setting_effects="approximately_normal",
    setting_effects_rationale="similar market conditions with no distinct groups of effects",
    new_setting_independent_draw=True,
)
assert cuped_combined.mean.point is not None
assert abs(cuped_combined.mean.point + 1 / 3) < 1e-9
assert cuped_combined.mean.lower is not None and cuped_combined.prediction.lower is not None
```

The combined point matches the CUPED example above, and both intervals are offered
for the same reason. To register an experiment by ID before it exists,
pass the same `Method` object its metric will bind:
`archive.register("checkout-cuped-east", ..., methods={"revenue": cuped})`.
For a definitions experiment, register the experiment itself, or
`register(experiment, replace=True)` before its first run is recorded: a by-ID
declaration of a bare covariate does not name the alias binding the run's hash records.

`register(experiment)` declares CUPED only for a mean or a conversion, without
clustering or a cap at a percentile, because synthesis combines no other estimate.
For a ratio metric, a clustered analysis or a percentile cap, it leaves the
metric unadjusted, so its runs are still added and the experiment still counts in
the archive's other summaries. A `methods=` entry beside the experiment only
confirms what it reads: an entry it would not store refuses at `register` with the
code and reason `add_run` would give below, and one naming another method than the
experiment decides with refuses `synthesis.target_mismatch` with reason
`declared_method_not_in_run`. Leave that metric out of `methods=`.

Each run is checked against these declarations when it is added. When `add_run`
refuses a run, it records nothing; after the fix, `add_run` the new run. Until an
experiment has had a run recorded or removed,
`register(<ID>, replace=True, ..., methods={})` clears its declarations; after
that they are fixed.

- `synthesis.target_mismatch` from `add_run`: the run has no estimate made with a
  metric's declared CUPED method. By `reason`:
    - `declared_method_not_in_run`: the run used another method, covariate or
      missing-value policy. Rerun with the declared method bound to the metric.
    - `covariate_not_named`: the run's CUPED estimate names no covariate. Name it
      ([the YAML before and after](cuped.md#combining-cuped-results-across-experiments))
      and rerun.
    - `recorded_before_cuped_hash_format`: the run was saved by an earlier release.
      Rerun with this release, or, before the experiment's first run is recorded,
      clear the declaration and add this run, which then contributes its unadjusted
      estimate if it has one.
- `synthesis.unsupported_evidence` from `add_run`: a metric declared CUPED with
  `methods=` has no estimate synthesis can combine, because the run analyzed it as a
  ratio, with clustering, or capped at a percentile. Rerun it as a mean or
  conversion without clustering, capped at fixed values if at all. When the
  metric cannot be analyzed that way, such as a ratio metric, clear the
  declaration before the experiment's first run is recorded, then add the run.
- `synthesis.identity_conflict` with reason `no_cell_for_member`: the run did not
  analyze a metric the experiment declares. Rerun with that metric analyzed, then
  `add_run`.
- `synthesis.identity_conflict` with reason `several_cells_match`: more than one
  estimate in the run matches a metric's declared method, for example the same method
  bound twice under different names. Keep one such method for that metric, rerun,
  then `add_run`.
- `synthesis.identity_conflict` with reason `several_reference_decision_cells`: the
  run has more than one whole-window decision estimate for a metric, so it does not
  say which one decided it. Keep one decision method for that metric, rerun, then
  `add_run`.
- `portfolio.archive.run_method_mismatch`, a warning: the run is recorded, but a
  metric declared unadjusted has no unadjusted estimate in it, so that metric's sets
  will refuse it. This happens when the run decided that metric with CUPED without
  declaring it, for example an experiment registered by ID without `methods=`, or a
  run given one decision method for every metric with `run(..., decision_method=...)`.
  Such a run cannot be saved with `results_store=`; it reaches the archive only when
  saved afterwards with `store.put(result.run)`. Bind methods per metric, or add
  `Method.unadjusted()` as a sensitivity method; rerun; `remove_run` and `add_run`.
  When the experiment cannot be rerun, combine without it:
  `combine(..., experiments=[...], inclusion_rule="runs without an unadjusted estimate of this metric")`,
  listing the experiments the warnings did not name.
- `synthesis.target_mismatch` with reason `covariate_not_named` from `records`: the
  experiment decided with an implicit `n_pre_periods` covariate, which
  `register(experiment)` leaves unadjusted. Before its first run is added, name the
  covariate ([the YAML before and after](cuped.md#combining-cuped-results-across-experiments)),
  rerun, and `register(experiment, replace=True)` with the rerun's experiment. Once a
  run was recorded or removed, rerun with `Method.unadjusted()` as a sensitivity
  method, `remove_run` and `add_run`, or take the `method_fixed` route below.
- `portfolio.archive.method_fixed`: an experiment's methods cannot change once it
  has had a run. Register the rerun under a new experiment ID with the method you
  want, and leave the first ID out of sets with `experiments=` and an
  `inclusion_rule`.

### Add a run saved in an earlier session

A later session can add a run without copying its analysis hash and run ID from
anywhere. List the experiment's saved runs, oldest first, and choose the run your
protocol names, ideally by its `run_id`; never take the latest or the best-looking
run.

<!-- invisible-code-block: python
archive.register(
    "checkout-east",
    program="checkout-v1",
    setting="east",
    independence_group="east",
    protocol_id="checkout/east/28-day-v1",
    registered_at=datetime(2026, 1, 5, tzinfo=UTC),
    planned_control=200,
    planned_treatment=200,
)
observed = pl.DataFrame(
    {
        "account": [f"east-{i}" for i in range(400)],
        "arm": ["current"] * 200 + ["new"] * 200,
        "revenue": [10.0 + i % 4 + (0.5 if i >= 200 else 0) for i in range(400)],
    }
)
experiment, reader = from_frame(
    observed,
    shape="summary",
    unit="account",
    group="arm",
    experiment_id="checkout-east",
    design=design,
    metrics=[MetricSpec(name="revenue", type="mean")],
)
run(experiment, reader, results_store=store, run_id="final-readout")
-->

```python
later = ParquetResultsStore("runs")
final = next(item for item in later.saved_runs("checkout-east") if item.run_id == "final-readout")
archive.add_run(later, final)
archive.save()
```

`metrics` and `methods` narrow the candidates, but two analyses that differ only in
their plan, such as alpha, list equal `metrics` and `methods`; choose among those
by the `run_id` your protocol names (their `analysis_spec_hash` differs). A rerun
does not replace an earlier run: no store method deletes a run, so every rerun stays
listed and `run_id` tells them apart. `add_run` refuses a listed run that changed
in the store after you listed it.

A listed run with `paired=True` was saved from a `JointCapture` and needs
`paired=` too. Keep each `capture.to_payload()` as a JSON file when you save the
run, under any name. In a later session, match the payload to the listed run by
its `run_manifest_hash`, replay it against the opened run and pass that capture:

<!-- skip: next "requires a paired run saved in an earlier session with its payload kept" -->

```python
import json
from pathlib import Path

from increment.portfolio import JointCapture

kept = [json.loads(path.read_text()) for path in Path("payloads").glob("*.json")]
payload = {p["run_manifest_hash"]: p for p in kept}[final.manifest_hash]
opened = later.open_run(final.experiment_id, final.analysis_spec_hash, final.run_id)
archive.add_run(later, final, paired=JointCapture.replay(payload, run=opened))
```

[Reuse saved experiments](reuse-experiment-history.md#bring-existing-saved-runs-into-an-archive)
replays a kept payload the same way. A paired run whose payload was not kept can
be added only in the session that saved it, with the capture it was saved from.

If the archive refuses a request:

- `portfolio.archive.changed_on_disk`: someone saved the file after you opened
  it. Open it again, repeat your change and save.
- `portfolio.archive.duplicate_entry`: from `create`, the file exists; use
  `ExperimentArchive.open`. For a registered program or experiment, pass
  `replace=True` to correct it. While the experiment has a recorded run, `replace`,
  a second `add_run` and `exclude` refuse; call `remove_run` first, which records
  when and why. Adding a metric to a program needs no removal. An excluded
  experiment takes no run and cannot be excluded again; from `replication_set`,
  leave it out of `experiments=`, since the set records the exclusion itself. An
  experiment that was excluded or had a run removed cannot move to another
  program with `register(..., replace=True)`; register it there under a new ID.
- `portfolio.archive.missing_entry`: from `open`, the file does not exist; start
  it with `ExperimentArchive.create`. From `save`, the file's directory does not
  exist; create it and save again. Otherwise register the program or experiment, or
  declare the metric by calling `add_program(..., replace=True)` with it added.
- `portfolio.archive.placeholder_experiment_id` from `register`: the experiment
  carries `frame` or `moments`, the ID a dataframe or moments builder uses when
  none is given. Pass `experiment_id=` to the builder; a run already saved under
  that ID registers when you pass the ID as a string.
- `portfolio.corpus.run_mismatch` from `add_run`: for a typo in the registration,
  correct it with `register(..., replace=True)`. For a run analyzed with other
  arms, rerun the analysis with the registered arms and add that run; relabeling
  the registration does not repair a reversed comparison, and until then the
  experiment is `run_not_added`. For a listed run that changed in the store since
  you listed it, list the store's runs again and choose the run your protocol
  names. For a `paired=` that disagrees with the run, pass the run's own paired
  capture, or one replayed from the payload kept for it, or none for a run saved
  without one.
- `portfolio.corpus.run_mismatch` from `records`: the archive's row no longer
  names the stored run. Restore `archive.json` from version control, or call
  `remove_run` and `add_run` with the right run.
- `portfolio.joint.replay_mismatch` from `add_run`, or from `JointCapture.replay`:
  the paired capture or the kept payload belongs to another run; pass this run's
  capture, or replay the payload whose `run_manifest_hash` equals the listed run's
  `manifest_hash`.
- `portfolio.joint.payload_sensitive` from `add_run`: a paired run with an arm of
  two units cannot be added with its pairing in any session, the one that saved it
  included. Recapture with more assigned units.
- `portfolio.archive.replication_set_mismatch`: the set was edited or built
  elsewhere, or the program changed after it was built (one of the program's
  experiments was excluded, or another was registered); build it again with
  `replication_set`, passing the same `experiments=` without any experiment
  excluded since and the same `inclusion_rule`, and say in `inclusion_rule` why a
  newly registered experiment is left out if it should not count.
- `portfolio.archive.unsupported_schema`: a file from a newer version needs a
  newer Increment; restore a damaged file from version control.
- `store.run.not_found` from `add_run`: the run may not have been saved, or was
  removed from the store after you listed it (for example, a damaged record moved aside). List the store's runs again; if it is gone, rerun
  with `results_store=store` (or `paired.save(store)`) and add that run. From
  `records`, either the store is another one (open the right store) or the run
  was removed: `remove_run` it, so the experiment becomes `run_not_added`, then
  add a rerun. Excluding it instead makes the program's selection
  `outcome_selected`, as below.
- `synthesis.target_mismatch` from `add_program` or `register`: the treatment
  and control name the same arm, either in the program or, after a program
  change, for the registered experiment the refusal names (its own `control=` or
  `treatment=` now equals the program's other arm). Declare the two arms the
  experiment compared, or correct that experiment with `register(..., replace=True)`.
  (A program change while one of its experiments has a recorded run refuses
  `duplicate_entry` first, as above.)
  From `register(experiment)`, `control=` or `treatment=` contradicts the
  experiment, the treatment is not an arm its allocation declares, or the
  allocation declares no arm besides the control. Pass the arm the experiment
  compared, or leave the argument out.
- `model.field.missing` from `register` naming `treatment`: the experiment's
  allocation declares several arms besides the control and none is the program's
  treatment. Pass `treatment=`.
- `model.field.type` from `register` naming `experiment`: pass an experiment ID or
  an `Experiment`. For an `Experiment` whose design does not name its control arm
  as text or keys its allocation by something other than arm names, rebuild it with
  a builder, or register it by ID.
- `design.mechanism_unsupported` from `register`: the experiment's design names a
  mechanism Increment does not support. Rebuild the experiment with a supported
  design.
- `portfolio.event.invalid_chronology` from `register`, `add_run`, `remove_run` or
  `exclude`: two dates are out of order. The refusal's `event` names the date and
  `limit` the bound it broke. From `add_run`, the pin is earlier than the run's
  `committed_at`, the experiment's `registered_at` unless its registration is
  backfilled, or its latest run removal. From `remove_run`, `at` is earlier than
  when the run was pinned. From `exclude`, `at` is earlier than the experiment's
  `registered_at` unless its registration is backfilled, or its latest run removal.
  From `register` with `replace=True`, `registered_at` is later than a removed run's
  pin or the exclusion. Pass the date the event actually happened.
- `model.field.range` from `add_run`, `remove_run` or `exclude`: `pinned_at` or
  `at` is in the future. Date it now or earlier.
- `model.field.type` or `model.field.length` from `exclude`: pass `at` as a
  timezone-aware datetime and a non-empty `reason`.
- `portfolio.archive.outcome_dependent_exclusion` from `combine`, or from
  `replication_set`, `records` or `corpus` with
  `selection="outcome_independent"`: the named experiments were excluded after a
  run was removed, so leaving them out depends on results already seen, and this
  program has no combined effect. To inspect the set, call `replication_set` with
  `selection="outcome_selected"`; for corpus evidence, call `corpus` with
  `selection="outcome_selected"`. `synthesize` and `estimate_trial_relationship`
  then refuse the set or corpus and `summarize_program` marks its rows invalid. An
  exclusion cannot be undone: to combine again, declare a new program version
  with `add_program` and register its experiments before their results.
- `model.field.missing` from `combine` or `replication_set` naming `metric`: the
  program declares more than one metric. Pass `metric=`.
- `model.field.missing` from `combine` or `replication_set` naming
  `inclusion_rule`: your `experiments=` list leaves out a registered experiment
  that is not excluded. Say in `inclusion_rule` why it is left out; the reason is
  saved with the set. For an experiment that never ran, `exclude` it instead.
- `synthesis.outcome_selected`, `synthesis.dependent` or
  `synthesis.unsupported_evidence` from `combine`, before any run is read: the
  selection is not `"outcome_independent"`; two experiments share an
  `independence_group`; or the program does not declare independent units, or
  the metric is transformed. Experiments that share
  assigned units or controls cannot be combined as independent replications; if
  a group was entered by mistake, correct it with `register(..., replace=True)`.
  While the experiment has a run, call `remove_run` first and `add_run` again
  after the correction; without its run the experiment is missing and the
  combined estimate is withheld. A program declared with dependent units or a
  transformed metric cannot be combined; one declared `one_fixed_look=False`
  can, and each run then contributes as above.
- A `synthesis.*` code from `records` on a run `add_run` accepted, such as a run
  with more than two arms: `remove_run` it and add a run analyzed with the
  registered two arms. Excluding it instead makes the program's selection
  `outcome_selected`, as above.

### Combine from a summary table

Many catalogs of past experiments kept each arm's count and mean, not a saved
run. Pass such a table as `summaries=`, with one row per experiment, and
`combine` computes each experiment's estimate from its row exactly as a run of
the same per-arm numbers would. Give `store=`, `summaries=` or both.

| Column | Required | Meaning |
|---|---|---|
| `experiment_id` | yes | A registered experiment of the program |
| `n_control`, `n_treatment` | yes | Units analyzed in each arm, whole numbers of at least 2 |
| `mean_control`, `mean_treatment`, `sd_control`, `sd_treatment` | one form | Each arm's mean and sample standard deviation (divided by n − 1) |
| `successes_control`, `successes_treatment` | or the other | For a metric whose values are 0 or 1, such as converted or not: units with a 1 in each arm |
| `assigned_control`, `assigned_treatment` | no | Units assigned to each arm, both or neither, at least the analyzed counts |
| `stopped_early` | no | `True` for an experiment stopped before its planned end; it is named in the caution `synthesis.monitored`, also when its recorded run is used, and its assigned units not measured are named in `synthesis.unfinished_units` |
| `metric` | no | The metric each row measured; rows for other metrics are ignored |

Rows for experiments outside the program's set are ignored too, so one catalog
can serve every program and metric. Registered planned counts give the
allocation the assignment check compares against. This example registers one
more market that only a catalog row describes, and also gives a row for north,
which has a run:

```python
archive.register(
    "checkout-central",
    program="checkout-v1",
    setting="central",
    independence_group="central",
    registered_at=datetime(2026, 1, 5, tzinfo=UTC),
    planned_control=200,
    planned_treatment=200,
)
summaries = pl.DataFrame(
    {
        "experiment_id": ["checkout-central", "checkout-north"],
        "metric": ["revenue", "revenue"],
        "n_control": [200, 200],
        "n_treatment": [200, 200],
        "mean_control": [11.5, 11.5],
        "mean_treatment": [11.75, 12.5],
        "sd_control": [1.12, 1.12],
        "sd_treatment": [1.12, 1.12],
    }
)
mixed = archive.combine(
    "checkout-v1",
    store=store,
    summaries=summaries,
    model="exchangeable",
    scale="difference",
    selection="outcome_independent",
    setting_effects="approximately_normal",
    setting_effects_rationale="similar market conditions with no distinct groups of effects",
    new_setting_independent_draw=True,
)
assert mixed.summary_rows.used == ("checkout-central",)
assert mixed.summary_rows.without_assigned_counts == ("checkout-central",)
assert mixed.summary_rows.ignored_for_runs == ("checkout-north",)
assert mixed.mean.lower is not None
```

A catalog often lacks planned counts. Pass the planned ratio of control to
treatment units instead: `combine(..., planned_split=(1, 9))` checks every row
without registered planned counts against a 1:9 split, and a mapping such as
`planned_split={"checkout-central": (1, 1), "checkout-east": (1, 9)}` gives one
per experiment ID. Registered planned counts take precedence, and a run is
checked against its own design. Without either, the row's assignment is not
checked: the intervals are kept and `result.cautions` names the experiment
(`synthesis.assignment_not_checked`). A mapping naming an experiment outside
the program refuses `portfolio.archive.missing_entry`, and a count that is not
positive refuses `model.field.range`, before any row is read.

When `store=` is given, an experiment with a run on record uses the run, and
its row is ignored. Without `store=`, every experiment uses its row, even one
with a run on record. An experiment with neither a run used nor a row is
missing with reason `summary_missing`, or `run_not_added` with the removal's
date and note when its run was removed; a row given for an experiment whose run
was removed is used instead. Either reason withholds the combined estimate
until a run or row is added. An experiment declaring CUPED cannot use its row,
which holds no covariate: it is unavailable with reason `summary_not_adjusted`
until you add its run.

`result.summary_rows` names the experiments computed from rows (`used`), those
of them without assigned counts (`without_assigned_counts`) and the rows
ignored for a run (`ignored_for_runs`), and counts the rows that matched no
experiment of the set and its metric (`unmatched_rows`). `to_frame()` shows the
lists in its `summary_row` column, and `synthesis_table` all of them in the
notes below the table. They last for the session only: `to_json` leaves them
out.

Rows for other programs and metrics are expected to go unmatched. When an
experiment you expected from the table is `summary_missing`, its reason's
`context["table_metrics"]` lists the metric names of the table's rows for it,
so a name spelled differently, such as `"Revenue"` for `"revenue"`, shows
there; when it is empty, no row has its experiment ID.

A row's estimate assumes what a run of an ordinary mean assumes: units were
randomized independently and analyzed as one fixed-horizon mean, without
clustering or a transformation. Without assigned counts, every assigned unit is
assumed analyzed, so units lost after assignment are not checked. When the
experiment has registered planned counts or a `planned_split`, the assignment
check compares the analyzed counts with that split instead, so uneven drop-out
between arms can still withhold the interval; without either, the assignment is
not checked and the result says so in its cautions. Give `assigned_*` when the
catalog has them.

When the catalog kept each arm's standard error of the mean instead of its
standard deviation, convert it first, SD = SE × √n:
`pl.col("se_control") * pl.col("n_control").sqrt()`. A row holding only an
experiment's estimate and its standard error cannot be combined: the arm means
and counts are what the assignment check and the qualified intervals use.

Every kept row is checked before any run is read, and nothing is combined when
one refuses. The refusal carries the first refusing row's code and `field`, and
`context["rows"]` lists every refusing row with its `position` (counted from 0),
`experiment_id`, `code` and `field`; correct them all and combine again:

- `moments.summaries.invalid`: a count below 2, successes outside 0 to n, or a
  non-finite value. Correct the cell `field` names.
- `model.field.type`: a row gives both value forms, neither, or only one of
  `assigned_control` and `assigned_treatment`.
- `model.field.range`: a negative standard deviation, or an assigned count
  below its analyzed count.
- `portfolio.archive.duplicate_entry`: two rows describe one experiment and
  metric; remove the repeated row.

Experiments that are not registered in an archive can still be combined from
per-arm numbers: build each one's moments with `moments_from_summaries`, run them
with `from_moments` and `run`, `capture` each run for your own `Member`, and
combine with `synthesize`, as in
[the first example](#register-the-comparisons-then-save-the-results).

### Why no interval?

A combined interval needs several conditions; when one fails, the estimate
stays and `mean.interval_reason` or `prediction.interval_reason` is
`synthesis.interval_not_qualified` with a `reason`:

- `percent_skew_too_large` (the mean only, with `leftover_bias`): on the
  percent scale, the bias skewed outcomes leave after the correction is more
  than 15% of the interval's standard error. Combine on `scale="difference"`
  for an interval.
- `setting_effect_distribution_unspecified`: the set states
  `setting_effects="unspecified"`. Pass `"approximately_normal"`, or leave it
  out to assume it, if true effects vary between settings roughly like a
  Normal distribution.
- `new_setting_not_an_independent_draw` (the new-setting range only): the set
  states `new_setting_independent_draw=False`. Pass `True`, or leave it out to
  assume it, only if a new setting is like a random draw from these.
- `estimated_se_not_qualified`: a common effect has no checked interval on
  either scale. Combine with `model="exchangeable"` for an interval, if a mean
  across settings answers your question, before reading results.
- `member_checks_not_met`: at least one experiment fails a check, and
  `result.qualifications` names each one with its own `reason`:
    - `assignment_check_failed`: the experiment's assignment check found an
      imbalance between arms. To combine without it, leave it out with
      `experiments=` and say why in `inclusion_rule=`, or, when it has no run
      on record, `exclude` it.
    - `observed_arm_below_200`: an arm has fewer than 200 units. Leave the
      experiment in: the combined point is still reported.
    - `observed_arm_counts_missing`: the run kept no units per arm; add a run
      that does.
    - `finite_variance_not_declared` or `positive_ratio_scale_not_declared`:
      declare `finite_variance=True`, or `positive_ratio_scale=True` for
      `percent`, on the program's `ArchivedMetric` with
      `add_program(..., replace=True)`, when it holds for the metric.
    - `covariate_imbalance` or `allocation_not_qualified`: a CUPED experiment
      falls short, as
      [above](#read-the-reasons-before-drawing-a-conclusion). For
      `allocation_not_qualified`, register equal planned counts; for many
      experiments at once, import a table of `experiment_id`,
      `planned_control` and `planned_treatment` with the other registration
      columns, using `register_frame(table, replace=True)`.

An assignment check that did not run withholds nothing; `result.cautions`
names the experiment, as [above](#read-the-reasons-before-drawing-a-conclusion).

The notes below a `synthesis_table` give the same reasons in words.

## See every experiment next to the combined effect

`combined.to_frame()` returns one row per experiment, then the combined effect
and, for an exchangeable set, the range for a new setting. `synthesis_table`
shows the same rows as a table with a forest plot; it needs the tables extra,
`pip install "increment[tables]"`.

```python
from increment.tables import synthesis_table

frame = combined.to_frame(backend="polars")
launches = pl.DataFrame(
    {
        "experiment_id": ["checkout-north", "checkout-south", "checkout-west"],
        "launched": ["2026-01-12", "2026-01-19", "2026-01-26"],
    }
)
experiments = frame.filter(pl.col("row_kind") == "experiment").join(launches, on="experiment_id")
assert experiments.height == 3
table = synthesis_table(combined)
```

Join other facts about each experiment to the frame on `experiment_id`, not
`setting`: a setting repeats when a market is tested again or in waves. The
frame's `se`, `reference` and `reference_df` columns are each experiment's own
sampling inputs, so you can re-run or check the combination in another tool
(metafor's `sei`, statsmodels' `sd_eff`). Wherever a number is missing, the
row's `*_reason_code` and `*_reason_context` columns say why; the table's Note
column says the same in words.

Each experiment's interval is its own unadjusted 95% interval on the set's
scale, computed from its saved estimate and standard error. It matches the
interval in the experiment's readout only when that readout used alpha 0.05
with no multiple-comparison adjustment; a readout that adjusted across several
metrics or arms shows a wider one. The note "The combined intervals are
approximate", or "Descriptive: no combined interval qualified", describes the
combined rows only.

A combined interval needs, from every experiment, observed arms of at least
200 units each, `finite_variance=True`, `positive_ratio_scale=True` on the
`percent` scale, and no assignment check that found an imbalance; a CUPED
experiment also needs equal registered planned counts and no covariate
imbalance warning. When an experiment misses one of these and that is the
reason the interval is withheld, the combined row's Note says so, and the notes
below the table give one line per missed check, such as "Experiments with fewer
than 200 units observed in an arm: north", naming the experiments that missed
it; a failed assignment check adds how to combine without the experiment. A note
also names the experiments whose assignment was not checked. When a combined
interval rests on a CUPED experiment that fills missing covariate values, a note
below the table says so.

The notes below the table also report the spread between experiments, one
statistic at a time, each followed by how to read it:

- **Q** tests whether the true effects differ between settings; a small p-value
  is evidence they do, and with few experiments a large one does not show they
  are the same.
- **I²** is the share of the observed spread between experiments that is not
  sampling noise; it grows with each experiment's sample size even when the
  spread of true effects stays the same, and with few experiments it is
  imprecise. It follows the rule [segment heterogeneity](heterogeneity-and-rollout.md)
  uses: the point is shown from 5 experiments and its 95% range from 3. The
  values are on the result as `heterogeneity.i2`, `i2_lb` and `i2_ub`.
- **τ** is the estimated spread of the true effects between settings, in the
  metric's unit on the `difference` scale and on the log-ratio scale on
  `percent`. A common-effect set does not estimate it, because its model
  assumes the true effects do not differ.

When the combined estimate is withheld, the spread is not estimated either, and
the note gives the reason.
