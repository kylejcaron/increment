# Learn across experiments

Use `summarize_program` to answer two questions at a historical cutoff: what did we declare or launch, and what did the original experiments measure? The same win count can hide different evidence. For example, effects of +2 and −1 orders with narrow intervals support opposite directions; the same points with intervals that include zero do not.

## Choose what to include

1. Choose the intervention class, metric, and cutoff before reviewing results. Start with the complete [decision roster](portfolio-decisions.md), including experiments that stopped or never produced a result.
2. From your historical catalog, select the definition version, treatment and control, population, measurement window, and one original terminal result per experiment. Do not use a later export or select the best-looking result. Record reused participants, shared controls, or shared groups of assigned units (such as the same stores) under the same `independence_group`.
3. Use the catalog's saved-run locator and expected manifest hash, recorded separately from the result you open. [Open the original run](../reference/artifacts-and-replay.md) by its exact experiment ID, analysis specification hash, and run ID. Use the original registration with `TrialEvidence.capture` and place the trial records in an `EvidenceCorpus` with `selection="outcome_independent"`. Keep unrun experiments and their recorded reasons.

## Join the saved runs and decisions

For each archive entry, record when its expected manifest was pinned (`pinned_at`) and when the run first became available (`available_at`). Both times must be before the cutoff; the time the run was computed is not enough. Supply the one archive entry designated by your historical catalog. If the run is missing, supply the recorded `unavailable_reason` instead of a run and pin. Do not substitute a newer catalog row for a historical one whose version is unknown.

For current runs, [reuse saved experiments](reuse-experiment-history.md) builds the corpus with `ExperimentArchive.corpus`, which reads each experiment's current run. A report as of a cutoff needs the run pinned at that cutoff, so build its corpus with steps 2-3 above. The archive does not record availability dates, so keep the dated `TrialAvailability` entries.

This example uses your catalog records and a results store you've already opened. Each catalog entry has either an exact saved-run location and manifest pin, or a recorded missing reason.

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
zero width. To show why a run was missing at a cutoff, record the reason in a
dated `TrialAvailability`; an undated corpus note doesn't establish when it
was known. `has_covariance` requires both covariance in the corpus and a
paired-evidence pin in the original saved run.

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

The report preserves any within-experiment adjustment for groups of assigned units. It does not calculate uncertainty across experiments, pool effects, correct for testing across experiments, or predict the next result. The declared-win fraction isn't a probability of future success. Two 10% gains on overlapping users need not add up to 20%: both changes could affect the same checkout behavior. To estimate the impact of deploying them together, use [a randomized comparison of the combined change](program-impact.md).
