# Learn across experiments

Use `ExperimentArchive.program_report` to answer two questions at a historical cutoff: what did we declare or launch, and what did the original experiments measure? The same win count can hide different evidence. For example, effects of +2 and −1 orders with narrow intervals support opposite directions; the same points with intervals that include zero do not.

## Choose what to include

1. Choose the intervention class, metric, and cutoff before reviewing results. These, the selection claim and any replication comparisons are yours; the [experiment archive](reuse-experiment-history.md) supplies everything else.
2. Record each program, experiment and run once in the archive, including experiments that stopped or never produced a result. The report's roster is every experiment of every program in the intervention class whose registration was available by the cutoff, the same roster as the [decision roster](portfolio-decisions.md). Each program in it must declare the metric, and each experiment needs a decision rule. Record reused participants, shared controls, or shared groups of assigned units (such as the same stores) under the same `independence_group`.
3. Pass `selection="outcome_independent"` when no experiment was left out because of its result. The archive refuses that claim with `portfolio.archive.outcome_dependent_exclusion` once an experiment was excluded, before the cutoff, after a run was removed, because its result had been seen. From `program_report`, pass `selection="outcome_selected"`, whose evidence rows are then invalid, or a cutoff no later than the earliest exclusion. From `corpus`, pass `selection="outcome_selected"`, or an `as_of` no later than the earliest exclusion.

## Join the saved runs and decisions

For each experiment, the report reads the run on record at the cutoff: pinned before the cutoff and not removed before it. A run pinned, removed or replaced at or after the cutoff does not change the report at that cutoff, so a report rebuilt later gives the same evidence rows. An experiment whose run was removed before the cutoff reports the removal's note, an excluded one its exclusion reason, and one that never had a run reports no pinned saved run.

Decision rows count the decisions, stops, launches and findings recorded in the archive. An experiment with no decision, stop, exclusion or finding recorded by the cutoff takes the decision its run's own decision plan gives, and `decision_derived_from` on its decision row names that run. In the report, that run is the one on record at the cutoff, so a report rebuilt after a run was replaced keeps the earlier run's decision, and a decision recorded after the cutoff does not change the report. `decision_roster` uses current runs and records instead, so it shows a decision recorded later from that decision's date. Registrations are not versioned: changing or re-dating a rule moves its undecided experiments' registration to the rule's new adoption time, so a report rebuilt at an earlier cutoff leaves them out.

To pool evidence beside the report, read the corpus at the report's cutoff with `archive.corpus(store, program, selection=..., as_of=cutoff)`; it holds the same runs. Without `as_of`, `corpus` reads current runs.

A program needs a decision rule before its first report. This example gives an existing program one, dated when the rule was adopted, then reports a results store you've already opened.

<!-- skip: next "requires the organization's experiment archive and saved results" -->
```python
from increment.portfolio import ExperimentArchive

archive = ExperimentArchive.open("history/archive.json")
archive.add_program(
    "checkout-v1",
    ...,  # the program's declared fields, unchanged
    replace=True,
    rule_id="checkout-ship",
    rule_version="1",
    rule_available_at=adopted,
)
archive.save()

report = archive.program_report(
    store, "checkout", metric="orders", cutoff=cutoff, selection="outcome_independent"
)
print(report.decisions.n_win, report.decisions.n_launched)
print(report.n_observed, report.n_missing_evidence, report.n_invalid_evidence)
for result in report.rows:
    if result.status == "observed":
        print(result.experiment_id, result.direction, result.interval_width, result.reason)
    else:
        print(result.experiment_id, result.status, result.reason)
```

The report keeps declared decisions and launches separate from measured
results. It uses the original additive estimates and bounds, not an interval
recomputed from the standard error. A positive point with an interval spanning
zero has a positive sign but an inconclusive direction.

If the original assignment balance check failed or the estimate covers only
part of the assigned population, the report keeps the measured interval but
does not use it to support a direction for assigned units. Read the row's
`reason` and `assignment_integrity`. An unavailable interval has no width, not
zero width. The archive dates why a run was missing at a cutoff with its
removal or exclusion; without an archive, record the reason in a dated
`TrialAvailability`. An undated corpus note doesn't establish when it was
known. `has_covariance` requires both covariance in the corpus and a
paired-evidence pin in the original saved run.

## Without an archive

`summarize_program` takes the same three inputs by hand: the complete roster of `PortfolioExperiment` entries, an `EvidenceCorpus`, and dated `TrialAvailability` entries. From your historical catalog, select the definition version, treatment and control, population, measurement window, and one original terminal result per experiment. Do not use a later export or select the best-looking result. [Open the original run](../reference/artifacts-and-replay.md) by its exact experiment ID, analysis specification hash, and run ID, capture it with the original registration using `TrialEvidence.capture`, and keep unrun experiments and their recorded reasons in the corpus.

For each entry, record when its expected manifest was pinned (`pinned_at`) and when the run first became available (`available_at`). Both times must be before the cutoff; the time the run was computed is not enough. Supply the one entry your catalog designates. If the run is missing, supply the recorded `unavailable_reason` instead of a run and pin. Do not substitute a newer catalog row for a historical one whose version is unknown.

<!-- skip: next "requires the organization's historical roster, archive catalog, corpus, and saved results" -->
```python
from increment.portfolio import TrialAvailability, summarize_program

archives = []
for entry in historical_archive:
    if entry.available_at >= cutoff:
        continue
    if entry.unavailable_reason is not None:
        archives.append(
            TrialAvailability(
                experiment_id=entry.experiment_id,
                available_at=entry.available_at,
                unavailable_reason=entry.unavailable_reason,
            )
        )
        continue
    if entry.pinned_at >= cutoff:
        continue
    opened = store.open_run(entry.experiment_id, entry.analysis_spec_hash, entry.run_id)
    archives.append(
        TrialAvailability(
            experiment_id=entry.experiment_id,
            available_at=entry.available_at,
            pinned_at=entry.pinned_at,
            manifest_hash=entry.expected_manifest,
            run=opened.run,
        )
    )

report = summarize_program(roster, corpus, cutoff=cutoff, archives=archives, metric="orders")
```

## Distinguish opposite directions from a reversal

Check [which comparisons use labels and saved metric definitions](reuse-experiment-history.md#what-increment-checks-and-what-you-declare) before interpreting opposite directions.

Opposite directions among comparable experiments are descriptive, even when the groups are independent. To ask about a specific replication, pass a `ReplicationComparison` available **before** the replication was registered. Record the original experiment and result cell hash, the replication's experiment ID, planned metric, control and treatment, and the original expected sign (`"positive"` or `"negative"`). Set `replication_alternative` if it isn't `"two-sided"`. The report verifies the later result against those plans and its separately pinned archive. Do not derive the declaration from the observed signs.

The original result must already have been available and its archive pinned
when you declared the comparison. If not, the report shows
`original_not_available_at_declaration`, not a reversal.
If the replication was captured before it was registered, the report shows
`replication_captured_before_registration`. The measured results stay visible,
but the comparison does not count as a prospective reversal.

A reversal requires the original interval to support the declared sign and the replication interval to support the opposite sign, for the same metric definition, population, and measurement window in distinct independence groups. If only the points change sign, the report says `sign_change_only`. If the comparison was not declared in time, it says `no_prior_declaration`. A missing result or shared independence group is not evidence of no reversal. Each reported comparison keeps both original rows so you can inspect the intervals.

The report preserves any within-experiment adjustment for groups of assigned units. It does not calculate uncertainty across experiments, pool effects, correct for testing across experiments, or predict the next result; a program's [track record](track-record.md) averages the effects with a range and gives a chance for the next one. The declared-win fraction isn't a probability of future success. Two 10% gains on overlapping users need not add up to 20%: both changes could affect the same checkout behavior. To estimate the impact of deploying them together, use [a randomized comparison of the combined change](program-impact.md).
