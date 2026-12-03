# Compare experiment trade-offs

Compare how one or two alternatives changed two or more metrics relative to the control. Start with measured differences. Probabilities need a joint capture and a design that has passed a calibration check.

## Compare measured trade-offs

Use `observed_frontier` with a completed fixed-time run of individually
randomized units. It compares unadjusted mean differences without
winsorization (capping extreme values). Each metric keeps its registered
measurement window; use the same window when the decision calls for it.
Runs from definitions, unit-day artifacts, unit summaries, unit panels, and
saved moments can supply this comparison.

Choose which direction is better for each metric before looking at the results. You can set one limit, called a guardrail, on the change in one objective. For example, a latency limit of −3 ms accepts changes of −3 ms or lower. Among options that meet the limit, an option is unbeaten if no other option is at least as good on every objective and better on at least one.

If an estimate covers only units with recorded outcomes, the report shows it but won't use it to judge all assigned units unless the counts match in both arms. If a missing value prevents a comparison, the affected status is `None`, not `False`. See the point's `reason` or `population` for details.

Check `report.assignment_integrity.status` before acting on the comparison.
`failed` means the original arm counts did not match the declared allocation
closely enough. Investigate the assignment records: the report still shows
measured effects, feasibility, and which options were unbeaten. `not_rejected`
means the check found no mismatch, not that assignment was proved valid.
An unchecked status, for example when saved moments lack original assignment
counts, is not a pass.

## Request joint probabilities

Use `capture_joint` with `from_definitions` or `from_frame(shape="summary")`.
Declare independent assignment. Every requested outcome must be recorded for
every assigned unit over the same period. If your registration names other
decision metrics, declare a separate analysis rather than dropping those
decisions. Separate means and standard errors don't show how the outcomes
varied together on the same units.

Record `planned_counts` by arm, with at least 200 planned units in each arm.
Set `approximately_normal=True` only if a joint normal model with similar
outcome variability across arms is reasonable. The planned and observed
control-to-alternative size ratios must match.
Ordinary independent 1:1 assignment seldom hits one of the exact balances:
with 400 units, about 4% of runs have exactly 200 in each arm. Don't drop
units to make the counts fit; use the measured comparison instead.

For joint probabilities, capture **exactly two metrics**. Each alternative
must have exactly **200 or 1,000 observed units**. The control must have the
same number or four times as many.

- **No limit:** one or two alternatives. With 800 units in control and 200
  per alternative, the experiment must have only one alternative.
- **Zero limit (no worsening):** the experiment must have one alternative.
- **Any other limit:** the report doesn't give probabilities.

With three or more captured metrics, the report shows measured trade-offs
without probabilities, even if you ask for just two objectives. With
strongly correlated outcomes, the calibration check did not establish that
the three-objective forecast was accurate enough.

Choose the limit before reading the effects. The forecast accounts for
outcomes measured together and for alternatives sharing one control.
The two-metric check covered specific simulated conditions, including an
effect standard deviation ten times the typical standard error. Passing
that check is not a guarantee for other experiments.

### Run a forecast

This example uses simulated data: 200 units in each arm, two outcomes per unit, and a limit of no increase in latency. Pass the live capture directly to `frontier`; you don't need to save it first.

```python
import numpy as np
import pyarrow as pa

from increment import MetricSpec, Randomized, from_frame
from increment.portfolio import (
    FrontierGuardrail,
    FrontierObjective,
    JointProtocol,
    capture_joint,
    frontier,
)

n = 200
is_express = np.repeat([False, True], n)
rng = np.random.default_rng(240)
shared, other = rng.normal(size=(2, 2 * n))
frame = pa.table(
    {
        "unit": np.arange(n * 2),
        "arm": np.where(is_express, "express", "current"),
        "spend": 10 + shared + 0.18 * is_express,
        "latency": 60 + 0.5 * shared + other - 0.12 * is_express,
    }
)
experiment, reader = from_frame(
    frame,
    shape="summary",
    unit="unit",
    group="arm",
    design=Randomized(
        control_group="current",
        allocation={"current": 1, "express": 1},
        allocation_scheme="independent",
    ),
    metrics=[MetricSpec(name="spend"), MetricSpec(name="latency")],
)
with reader:
    paired = capture_joint(
        experiment,
        reader,
        protocol=JointProtocol(
            metrics=("spend", "latency"),
            planned_counts=(("current", n), ("express", n)),
            approximately_normal=True,
        ),
    )
report = frontier(
    paired,
    objectives=(
        FrontierObjective(metric="spend", direction="increase"),
        FrontierObjective(metric="latency", direction="decrease", unit="ms"),
    ),
    guardrails=(FrontierGuardrail(metric="latency", bound=0),),
)
print("Option: meets limit / meets limit and is unbeaten")
for option in report.options:
    print(
        f"{option.arm}: {option.probability_feasible:.0%} / "
        f"{option.probability_feasible_and_nondominated:.0%}"
    )
```

<!-- output -->
```text
Option: meets limit / meets limit and is unbeaten
current: 100% / 34%
express: 67% / 67%
```

The control always meets the zero limit because its change is zero. Under the model, `express` meets the limit and is unbeaten in about 67% of draws. That percentage is out of **all** draws, not just the ones that meet the limit. The simulation error reported in `max_mc_standard_error` doesn't account for a poor normal approximation. These are not confidence levels or recommendations to ship.

If probabilities are `None`, check `report.probability_reason_code`. For example, `planned_enrollment_missing` means the capture didn't include planned counts; `calibration_profile_not_qualified` means the design was tested but didn't pass. An ordinary run still shows measured trade-offs with `joint_evidence_missing`.

## Save and replay later

`paired.save(store)` writes the run, not the exported summaries. Use `paired.to_payload()` to get the summaries and save them separately. Export and replay are blocked if any arm has only two units. Larger summaries aren't anonymous either: use the same access controls as for the source outcomes.

This example uses a temporary store and keeps the exported record in memory. For later replay, record the saved run's IDs in a trusted place. Open the run using those IDs, not the ones in the exported record.

```python
from tempfile import TemporaryDirectory

from increment.portfolio import JointCapture
from increment.store import ParquetResultsStore

with TemporaryDirectory() as directory:
    store = ParquetResultsStore(directory)
    recorded = paired.save(store).run
    payload = paired.to_payload()
    expected = store.open_run(
        recorded.experiment_id,
        recorded.analysis_spec_hash,
        recorded.run_id,
    )
    verified = JointCapture.replay(payload, run=expected)
    replayed = frontier(
        verified,
        objectives=report.objectives,
        guardrails=report.guardrails,
    )
    assert replayed == report
```

Both results stores support this workflow. If the run has a registered decision plan, pass `decision_log=log` to `paired.save` to record its family decisions. See [saved formats](../reference/saved-formats.md#paired-outcome-records) for compatibility and error codes.

## Compare effects across experiments

Use an evidence corpus to keep the original results for a set of experiments,
including those with no result. Choose the experiments, comparisons, and
readouts without looking at their outcomes. Record the archived definition
version and manifest for each run. Use the same `independence_group` for
experiments whose estimates may share sampling error. The estimator refuses
to count them as independent.

See [reuse saved experiments](reuse-experiment-history.md) to reopen paired summaries alongside their original runs.

`estimate_trial_relationship` compares two or more additive mean effects
across independent experiments with matching metric definitions, interventions,
populations, and observation windows. It subtracts average sampling
covariance from the covariance of observed estimates. This matters because
estimates from the same units can move together even when their true effects
don't. The result describes association; it doesn't show that changing one
metric causes or predicts a change in another.
Check [which declarations must match](reuse-experiment-history.md#what-increment-checks-and-what-you-declare) before interpreting a relationship.

The rows and columns of each matrix follow `relationship.metrics`. You can
request a subset of jointly captured metrics in a new order, but can't
combine separate pairwise captures. Supply at least three comparable
experiments. If there is sampling noise in every direction, the correction
needs more experiments than metrics to yield a usable matrix. A precise
estimate may require more.

This example captures four independently assigned experiments on synthetic
data. The experiment roster and the comparison with `express` are fixed
before the results are read.

```python
import pandas as pd

from increment import Randomized, from_frame
from increment.portfolio import (
    EvidenceCorpus,
    JointProtocol,
    TrialEvidence,
    TrialRegistration,
    capture_joint,
    estimate_trial_relationship,
)

metrics = ("spend", "latency", "sessions")
trials = []
for i, (spend, latency, sessions) in enumerate([(-4, 4, 2), (0, 2, -2), (2, 1, 2), (2, -7, -2)]):
    trial_id = f"checkout-{i}"
    units = pd.DataFrame(
        {
            "unit": range(8),
            "arm": ["current"] * 4 + ["express"] * 4,
            "spend": [-1, -1, 1, 1] + [spend - 1, spend - 1, spend + 1, spend + 1],
            "latency": [-1, 1, -1, 1] + [latency - 1, latency + 1, latency - 1, latency + 1],
            "sessions": [-1, 1, 1, -1] + [sessions - 1, sessions + 1, sessions + 1, sessions - 1],
        }
    )
    experiment, reader = from_frame(
        units,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="current",
            allocation={"current": 1, "express": 1},
            allocation_scheme="independent",
        ),
        metrics=dict.fromkeys(metrics, "mean"),
        experiment_id=trial_id,
    )
    with reader:
        paired = capture_joint(experiment, reader, protocol=JointProtocol(metrics=metrics))
    trial = TrialRegistration(
        experiment_id=trial_id,
        control="current",
        treatment="express",
        definition_version="checkout-v1",
        expected_manifest=paired.run.manifest_hash,
        intervention_class="checkout layout",
        population="eligible shoppers",
        observation_window="seven days",
        independence_group=trial_id,
    )
    trials.append(TrialEvidence.capture(trial, paired.run, joint=paired))

archive = EvidenceCorpus(trials=tuple(trials), selection="outcome_independent")
restored = EvidenceCorpus.from_json(archive.to_json())
relationship = estimate_trial_relationship(restored, metrics=metrics)
assert relationship.metrics == metrics
assert relationship.true_effect_correlation_matrix is not None
assert relationship.true_effect_correlation_matrix[0][1] < 0
```

For an experiment that never ran, keep the registration in a `TrialEvidence`
record with `unavailable_reason`. A corpus can also retain results archived
without paired evidence. The relationship estimate refuses both cases
instead of dropping trials. Separate standard errors can't recover the
sampling covariance. Pairing must come from the original `capture_joint`
run on a summary frame or warehouse definitions. If the correction leaves
no variation in one metric or produces an invalid covariance, the result
keeps the observed estimates and returns `None` for the corrected matrix.

Build the corpus from an experiment archive with `ExperimentArchive.corpus`, as
in [reuse saved experiments](reuse-experiment-history.md). It registers each
experiment from the archive, opens its recorded run, checks the run's manifest
with `TrialEvidence.capture` and replays its paired summary. Without an archive,
pass each run's original definition version and expected manifest to
`TrialRegistration`; don't use today's catalog row to fill a missing historical link.
`from_json` checks a corpus's structure, not who produced it. Protect the
file like the original outcomes.
