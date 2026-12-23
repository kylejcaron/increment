# Report a program's track record

One call summarizes what a program's experiments achieved: their average effect,
what the next similar experiment may do, how often they won, and which experiments
were left out and why.

<!-- invisible-code-block: python
from datetime import UTC, datetime

import numpy as np
import polars as pl

from increment import AnalysisPlan, InferenceSpec, MetricSpec, Randomized, from_frame, run
from increment.portfolio import (
    ArchivedMetric,
    DeploymentEvent,
    ExperimentArchive,
    TerminalDecision,
)
from increment.store import ParquetResultsStore

store = ParquetResultsStore("runs")
archive = ExperimentArchive.create("archive.json")
registered = datetime(2026, 1, 5, tzinfo=UTC)
decided = datetime(2026, 3, 1, tzinfo=UTC)
archive.add_program(
    "checkout",
    intervention_class="checkout",
    intervention="new checkout",
    comparator="current checkout",
    population="eligible checkout accounts",
    observation_window="first 28 days after assignment",
    randomization_unit="account",
    control="current",
    treatment="new",
    one_fixed_look=True,
    independent_units=True,
    metrics={
        "revenue": ArchivedMetric(
            "28-day revenue per account", "USD", untransformed=True, finite_variance=True
        )
    },
    rule_id="checkout-ship",
    rule_version="1",
    rule_available_at=registered,
)
effects = (0.9, -0.3, 1.6, 0.2, 0.0, 2.4, -0.8, 0.5, 1.1, 0.7, 1.3)
for index in range(12):
    experiment_id = f"checkout-{index + 1:02d}"
    archive.register(
        experiment_id,
        program="checkout",
        setting=experiment_id,
        independence_group=experiment_id,
        registered_at=registered,
    )
    if index == 11:
        continue  # checkout-12 has no run yet
    rng = np.random.default_rng(index)
    # checkout-10 lost 400 accounts from its new group, so its assignment check fails.
    sizes = (2000, 1600) if index == 9 else (2000, 2000)
    accounts = pl.DataFrame(
        {
            "account": [f"{experiment_id}/{j}" for j in range(sum(sizes))],
            "arm": ["current"] * sizes[0] + ["new"] * sizes[1],
            "revenue": np.concatenate(
                [rng.normal(50, 12, sizes[0]), rng.normal(50 + effects[index], 12, sizes[1])]
            ),
            "day": [j % 28 for j in range(sum(sizes))],
        }
    )
    # checkout-11 was checked as it ran.
    monitored = (
        {
            "plan": AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean")),
            "exposure_date": "day",
        }
        if index == 10
        else {}
    )
    experiment, reader = from_frame(
        accounts,
        shape="summary",
        unit="account",
        group="arm",
        experiment_id=experiment_id,
        metrics=[MetricSpec(name="revenue", type="mean")],
        design=Randomized(
            control_group="current",
            allocation={"current": 0.5, "new": 0.5},
            allocation_scheme="independent",
        ),
        **monitored,
    )
    with reader:
        run(experiment, reader, results_store=store)
    (saved,) = store.saved_runs(experiment_id)
    archive.add_run(store, saved)
outcomes = ("win", "loss", "win", "inconclusive", "loss", "win", "loss", "win")
for index, outcome in enumerate(outcomes):
    archive.record(
        f"checkout-{index + 1:02d}",
        TerminalDecision(
            outcome=outcome,
            rule_id="checkout-ship",
            rule_version="1",
            occurred_at=decided,
            available_at=decided,
        ),
    )
for experiment_id in ("checkout-01", "checkout-03", "checkout-06"):
    archive.record(
        experiment_id, DeploymentEvent(occurred_at=decided, available_at=decided, launched=True)
    )
-->

```python
record = archive.track_record("checkout", store=store)

average, upcoming, decisions = record.average, record.next_experiment, record.decisions
print(
    f"Average: {average.estimate:+.2f} ({average.lower:+.2f} to {average.upper:+.2f}),",
    f"{average.n_included} of {average.n_selected} experiments",
)
print(
    f"Next: {upcoming.probability_increase:.0%} chance of an increase,",
    f"{upcoming.lower:+.2f} to {upcoming.upper:+.2f}",
)
print(
    f"Decisions: {decisions.n_win} of {decisions.n_completed} won, {decisions.n_launched} launched"
)
```

<!-- output -->
```text
Average: +0.91 (+0.67 to +1.14), 10 of 12 experiments
Next: 77% chance of an increase, -1.75 to +3.33
Decisions: 4 of 8 won, 3 launched
```

`archive` is your [experiment archive](replication-synthesis.md#results-in-a-store)
and `store` the results store its runs were saved in. Here the program `checkout`
has twelve experiments on 28-day revenue per account, in USD.

## What each line answers

**Did these experiments help, on average?** `record.average` is the average of the
included experiments' effects, losses included: here +$0.91 per account. The 95%
range, +$0.67 to +$1.14, is where the average true effect of these experiments
should lie. On simulated programs such ranges held the true average about 95% of
the time in most cases, and less often in
[a few hard ones](../limitations.md#a-track-records-ranges-are-measured-not-guaranteed).
A true effect is what an experiment would show with unlimited units, without
sampling noise. The average describes these experiments. It is not a forecast for
the next one.

**What will the next one like these do?** `record.next_experiment` gives the
chance that the true effect of the next similar experiment is an increase, 77%,
and a 95% range for that effect, −$1.75 to +$3.33. It comes from a model in which
most ideas do little and a few do a lot, fitted to these experiments. The range is
wider than the average's because single experiments vary more than their average.
It says "increase", not "win": the archive does not record whether an increase in
this metric is good.

**How often did they win?** `record.decisions` counts the recorded decisions: 4 of
the 8 decided experiments won, and 3 were launched. Experiments without a decision
rule still count in the average and the next-experiment line; a caution names
them.

**Which experiments count?** `record.experiments` has one line per experiment,
included with the estimate used or left out with its reason:

```python
for line in record.experiments:
    if line.status == "left_out":
        print(line.experiment_id, line.reason.code)
```

<!-- output -->
```text
checkout-10 synthesis.assignment_integrity_failed
checkout-12 run_not_added
```

`checkout-10` failed its [assignment check](srm-diagnostics.md): its groups are
not the sizes the design planned, so they may not be comparable. `checkout-12` has
no run yet. `record.cautions` names what the numbers rest on without being
checked, each with the experiments it covers.

To see it all at once, with every reason and caution in words, make a table. It
needs the `tables` extra and displays in a notebook:

```python
from increment.tables import track_record_table

table = track_record_table(record)
```

## Which experiments are included

Each experiment is judged on its own, so one bad experiment never hides the rest.

- **Left out, named with its reason:** no run or summary row, no estimate, a failed
  assignment check, assigned units without an outcome, or a run that
  [`combine`](replication-synthesis.md) would refuse, such as a clustered or ratio
  analysis or a run that changed after it was added.
- **Included, named in a caution:** an assignment that was not checked, fewer than
  2,000 units in the smaller group, a [CUPED](cuped.md) experiment whose
  pre-period measure differs between groups, CUPED with unequal groups, an
  experiment checked as it ran, and a recorded stop.

**Capped outliers.** Experiments whose outliers are capped at the same fixed value
combine. One capped differently from most, or not capped when most are, is left
out by name. When two caps tie for the most common, the call refuses; choose the
experiments with `experiments=`. A cap at a percentile cannot be used, because its
value differs from test to test.

**CUPED with unequal groups.** CUPED fitted to unequal groups pulls an average
slightly, and more so as such experiments add up. They keep CUPED, with a caution,
when the smaller group has at least 1,000 units and the set has few enough of them
(about 220 in 500). Otherwise they use their unadjusted estimate, and one without
it is left out. In the hardest case measured, 1,000 units in the smaller group, a
9 to 1 split, very skewed revenue and a pre-period measure that tracks revenue
closely (correlation .9), the average's 95% range covered about 92% of the time
instead of 95%.

**Small groups.** Below 2,000 units in the smaller group, skewed outcomes can make
the range too narrow; those experiments are named in a caution.

## Experiments checked as they ran or stopped early

An experiment checked as it ran can stop on a good day, so its estimate reads
high, and the average leans high with it. Adding experiments does not shrink that
lean. From 10 experiments on, the average corrects only those experiments: they
take their effects from the model behind the next-experiment line, and the others
enter as measured. `average.measured` keeps the plain average of what was
measured, and the caution `track_record.average_corrected` names the corrected
experiments. Below 10 experiments the plain average is shown, with a caution.

!!! warning "Many experiments checked as they ran"
    The correction works best when few experiments need it. On 500 experiments, the
    corrected average's 95% range covered 95% of the time when 10% were checked as
    they ran, 88% when half were and 75% when all were. The plain average covered
    94%, 60% and 27%. The caution `track_record.many_monitored` appears from about
    160 such experiments in 500, or 71 in 100.

## Few experiments

With fewer than two usable experiments, both lines are unavailable: every number
is `None` and `reason` says why. From 2 to 9, both are shown with the caution
`track_record.few_experiments`: the next-experiment line then leans on its model's
assumptions.

## A record as of a past date

`archive.track_record("checkout", store=store, as_of=...)` gives the record as the
archive stood then: the experiments registered by then, each with the run on
record just before it, and only the decisions, launches and stops recorded by then.
A run added or a decision recorded later does not change it, so a report rebuilt
next year matches the one sent today. A run brought in from another system counts
from the date given as `pinned_at` when it was
[added](reuse-experiment-history.md#bring-existing-saved-runs-into-an-archive), so
give it the original date. Rows of a summary table passed as `summaries=` carry no
date; with `as_of` they are used as they stand and named in a caution.

## The average is not the program's impact

The average is the effect per account in each experiment's own population and
window. It does not count how many accounts got each launched change, or for how
long, so it is not what the program added to the business. To measure that
directly, compare the program's changes with a [holdout](program-impact.md).

## When to use something else

- [`combine`](replication-synthesis.md) for the average over all similar settings,
  a single shared effect, or a result you can save. Its range for a new setting
  assumes effects spread evenly around their average; for the next experiment, read
  `next_experiment` here.
- [A learned prior](priors-and-decisions.md#historical-evidence-predict-the-next-true-effect)
  to feed past experiments into one new experiment's analysis.
- [`program_report`](learn-across-experiments.md) for the list of decisions checked
  against the runs pinned at a cutoff.

The ranges' coverage was measured on simulated programs; see the
[validation record](../reference/validation-evidence.md#ev-program-track-record)
and the [limitations](../limitations.md#a-track-records-ranges-are-measured-not-guaranteed).
