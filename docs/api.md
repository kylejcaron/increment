# API Reference

Use `increment` for workflow entry points and caller-authored configuration.
Receive-only result types are in `increment.results`; specialized power solvers
are in `increment.power`.

## Start here

::: increment.from_frame

::: increment.from_switchback_frame

::: increment.from_definitions

::: increment.from_unit_day_artifact

::: increment.from_moments

::: increment.run

::: increment.ExperimentReader

::: increment.RunResult

::: increment.render

::: increment.runnable

`increment.runnable(experiment, metric)` returns a `Runnable` for each method.
Its `static_refusals` are known incompatibilities, `deferred_checks` need data,
and `unknown` requirements cannot be established offline. No static refusal
is not a promise that execution will succeed; see
[checking an experiment](guides/experiment-specifications.md).

::: increment.estimators.MetricTrends

::: increment.Definitions

`increment.__version__` reports the installed package version.

`Experiment` is the immutable execution specification. `ExperimentDefinition`
is the experiment declaration written in definitions and returned by
`increment.workflows.experiment_definition`; custom evidence providers use it
for experiment metadata.

::: increment.ExperimentDefinition

## Compatibility policy

This policy defines the compatibility promise beginning with release 1.0.0. It
does not claim that the current alpha release is 1.0.0 or already has this
promise. Before 1.0.0, compatibility between prereleases is not guaranteed.
This section covers interfaces, persisted formats, and migrations—not
statistical certification. A stable interface does not establish that a
method's assumptions fit your experiment. See [Statistical limitations](limitations.md)
for method assumptions and the [capability table](reference/capabilities-by-entry-point.md)
for what runs on each entry point.

### Covered contracts

The machine-checked [public manifest](https://github.com/kylejcaron/increment/blob/main/tests/public_exports.txt)
is the import promise from 1.0.0. It lists one user task per name, grouped by
namespace:

- `increment` for workflow entry points and caller-authored declarations;
- `increment.estimators`, `increment.power`, `increment.results`, and
  `increment.evidence` for estimation, planning, received results, and custom providers;
- `increment.artifacts`, `increment.digest`, and `increment.store` for
  artifact publication, integrity verification, and saving and reopening runs;
- `increment.dashboard`, `increment.tables`, and `increment.simulate` for
  presentation and synthetic data;
- `increment.portfolio` for reporting experiment decisions and measuring rollout impact;
- `increment.errors` for errors and warnings callers catch;
- `increment.query` for `build_panel_for_metric`, `panel_sql`, and `summary_sql`.
  Each operates on an `(experiment, reader)` pair; SQL previews preserve
  their optional-breakout defaults and use adopted SQL as the summary fallback.
- `increment.workflows` promises only `materialize`, `export_moments`,
  `breakout_summaries`, `factor_summaries`, `experiment_definition`, `metrics`,
  `compiled_decision_plan`, `available_metrics`, `unit_counts`, `srm`,
  `trigger_rates`, `allocation_history`, `health_check`,
  `assignment_diagnostic`, `planning_baseline`, `capture_sequential`, and
  `sequential_snapshot`.
  These functions operate on an `(experiment, reader)` pair; the experiment
  definition inspection returns the semantic source declaration, not the
  kernel execution request. A sequential capture is kept by the reader's
  source, so the next `run(experiment, reader)` and `export_moments` with
  that reader read it.
- `increment.artifacts.artifact_context` and `publish_unit_day_artifact`
  operate on an `(experiment, reader)` pair; publication retains trusted
  extension selection and refresh semantics. `WarehouseArtifactStore`
  implements the artifact store contract for warehouse publication.
- `increment.estimators` conditional-effect operations `estimate_cate`,
  `validate_cate`, `targeting_rule`, and `select_targeting_rule`, and the
  whole-site estimate `sitewide`, operate on an `(experiment, reader)` pair;
  their remaining parameters are unchanged. The data-only array kernels in
  `increment.estimation.targeting` and `increment.estimation.sitewide`, and the
  `increment.power` solvers, take no source.

The promise covers the listed public names and their signatures (new optional
parameters only); result fields and schemas, including row sets, null reasons,
and interval reference/guarantee labels (new fields only, never renamed or
reinterpreted); stable error codes and their named context keys (message text
may change); each saved format and the versions its readers accept, listed in
the [saved-format table](reference/saved-formats.md); and identity hashes,
including `Experiment.hash()`, `View.hash()`, and `scope_key`.

Other modules, underscore names, registry and dispatch helpers, private
research kernels, and the `increment.experimental` namespace are not covered
by this promise and may change without notice.

### Change and forward-compatibility rules

Public additions may ship in minor releases. To remove or change a promised
contract, first deprecate it with a warning and state the release in which it
will be removed. Removal happens in the next major release. Clean cutovers
without an alias remain appropriate for private code only.

An older release refuses data written in a newer saved format with a coded
upgrade-required error. It does not guess how to interpret unknown data or
silently upgrade it. The saved-format table identifies the supported versions
and refusal codes.

### Support matrix

The package requires Python 3.12 or newer (`>=3.12`). Core and dataframe analysis
are tested on Python 3.12–3.15; warehouse workflows are tested on 3.12–3.14.
DuckDB-backed extras on Python 3.15 need a compatible DuckDB wheel. The dependency
floors below describe supported configurations, not a claim that the current
alpha release is 1.0.0. Dependency changes are reflected in `pyproject.toml`.

| Installation | Dependency floors |
| --- | --- |
| Core | Pydantic 2.14.1, packaging 24.0, NumPy 2.5.4, SciPy 1.18.1, Narwhals 2.27.1, PyArrow 26.0.0 (25.0.0 excluded); PyYAML 6.0.1 on Python 3.12, 6.0.2 on 3.13, and 6.0.3 on 3.14 and newer |
| `warehouse` extra | Ibis 10.1.0 on Python 3.12–3.13 and 11.0.0 on 3.14; SQLGlot `>=30.14,<30.18` (the verified compatible warehouse-extra range) |

The standalone `tables` extra accepts pandas 3.1; its CoefTable rendering path
does not require Ibis. The `warehouse` extra retains `pandas>=3.0.5,<3.1`
because Ibis 12 reads a deprecated pandas option that raises under this
project's warnings-as-errors policy. Warehouse installs therefore include
pandas directly, and `demo` inherits the same restriction through `warehouse`.
The `dashboard` extra remains capped at `<3.1`; no dashboard-only pandas 3.1
support is claimed.

These floors describe supported dependency combinations, not statistical
certification. Optional extras have their own dependencies in `pyproject.toml`.

### Numerical corrections

A bug fix may change a previously incorrect numerical answer. Disclose
numerical corrections in release notes; compatibility does not preserve wrong
values.

### Current changes

- [A program's track record](guides/track-record.md): `ExperimentArchive.track_record(program, store=...)` returns a `TrackRecord` with the average effect of the program's experiments and its 95% range, the chance that the next similar experiment's true effect is an increase with a range for it, the decision and launch counts, and one line per experiment, included or left out with its reason. `as_of=` gives the record as the archive stood then. `increment.tables.track_record_table` shows it with every reason and caution in words. `ExperimentArchive.combine` now defaults `model="exchangeable"` and `selection="outcome_independent"`.
- [What launched experiments added up to](guides/track-record.md#what-the-launched-experiments-added-up-to): `TrackRecord.shipped_impact(exposure)` takes a table of `experiment_id` and `units` and returns a `ShippedImpact`: a 95% range and best guess for the sum of units times true effect over the launched experiments, corrected for launching experiments with good results, beside the sum of their measured effects, with one row per launched experiment counted or left out with its reason. `increment.tables.shipped_impact_table` shows it.
- [Combining percent lifts](guides/replication-synthesis.md#read-the-reasons-before-drawing-a-conclusion): the scale `log_ratio` is now `percent` in `combine`, `replication_set`, `ReplicationSet`, `Replication` and `to_frame`. Each unadjusted percent lift is combined less its small-sample bias, half the difference between its groups' relative variances, which the record keeps as `relative_variances`; an experiment row still shows the run's own estimate, and CUPED lifts are combined as estimated. Results record `qualification_version="replication_v4"`, or `"replication_v5"` with a CUPED estimate, on both scales; a difference-scale result is otherwise unchanged. A saved result naming `log_ratio` or an earlier version refuses `synthesis.invalid_wire`.
- [Percent sets judged by their data](guides/replication-synthesis.md#read-the-reasons-before-drawing-a-conclusion): the bias skewed outcomes leave in percent lifts after their correction is measured from each set against its mean interval's standard error. Above .05 of it the result carries the caution `synthesis.percent_skew` (`leftover_bias`); above .15 the mean interval is withheld with reason `percent_skew_too_large` and the estimate stays. [`ExperimentArchive.track_record(..., scale="percent")`](guides/track-record.md#percent-changes) gives the record in percent changes by the same rule, with the average's range widened for skewed outcomes; `TrackRecord.scale` and a `scale` frame column say which, and `shipped_impact` on a percent record refuses `model.field.literal`.
- Combined replication results flag differences in saved metric hashes. Matching hashes do not establish that the experiments measured the same outcome.
- [Reuse saved experiments](guides/reuse-experiment-history.md) for replication estimates, cross-metric relationships and a prior for a new experiment.
- `ReplicationSet`'s `inclusion_rule`, `independence_basis` and `model_rationale` are optional, and `dependence` defaults to `"independent"`.
- `increment.portfolio.ExperimentArchive` writes archive file version 2 with dated decision rules, registrations, runs and recorded decisions, stops, launches and findings. `protocol_id` is optional; `backfilled=True` accepts earlier facts while keeping an experiment out of views before its registration. Rule dates use `rule_available_at`. `record`, `remove_event`, `recorded_events`, `register_frame` and `record_frame` maintain those facts; the two frame imports are all-or-nothing. A missing or unknown column refuses before any row is read; when a row refuses, the refusal is the first refusing row's and its context's `rows` lists every refusing row with its position, experiment ID, code and column. `decision_roster(store, ...)` derives an undecided experiment's decision from its current run's own plan and `decision_derived_from` names that run; recorded decisions still take precedence. `Member.protocol_id` is optional too. The [reuse guide](guides/reuse-experiment-history.md) covers backfilled registrations; the [decision guide](guides/portfolio-decisions.md) covers derived decisions and historical imports.
- `ResultsStore.saved_runs` and `increment.store.SavedRun` list an experiment's saved runs, oldest first, in the Parquet and warehouse stores; see [find a saved run in a later session](guides/experiment-specifications.md#find-a-saved-run-in-a-later-session). `ResultsStore` now requires `saved_runs`, so a custom store passed where a `ResultsStore` is typed (`JointCapture.save`, `ExperimentArchive.add_run`, `records`, `corpus`) must add it to pass type checks; `run()` is unaffected. `open_run` without a run ID breaks equal save times by run ID. `history` rows and `saved_runs` come back in save-time, run-ID, analysis-hash order; history rows carry no save time. Parquet and warehouse read errors from the file system or backend, such as a permission or timeout error, are raised unchanged rather than reported as a damaged record. Parquet `store.run.corrupt` refusals name the damaged file under `path`.
- `ExperimentArchive.add_run` accepts a `SavedRun` from `saved_runs` and refuses `portfolio.corpus.run_mismatch` when the stored run changed since it was listed. Its refusal for a paired run passed without `paired=` now names a capture replayed from the payload kept when it was saved as well as the original. `pinned_at=` dates a run brought in from a catalog at the catalog's pin instead of now; see [bring existing saved runs into an archive](guides/reuse-experiment-history.md#bring-existing-saved-runs-into-an-archive).
- Facts recorded out of order refuse `portfolio.event.invalid_chronology` in the decision ledger, the program report and the experiment archive, and its context gains `limit`, the bound the date broke. `ExperimentArchive.register`, `remove_run` and `exclude` raise it where they raised `model.field.range` for a date out of order, and `add_run` raises it for a pin before the run was saved, the experiment was registered or its latest run was removed. For the time arguments of `add_run` (`pinned_at`), `remove_run` and `exclude` (`at`), `model.field.range` now means only a date in the future, which `remove_run` and `exclude` used to accept. The historical prior refuses a run that does not match its pin with `portfolio.corpus.run_mismatch` (was `synthesis.identity_conflict`) and a receipt available before its run was saved with `portfolio.event.invalid_chronology`. `portfolio.program.duplicate_archive` gains the context key `reason`.
- `ExperimentArchive.register`'s first parameter is now `experiment` (was `experiment_id`) and takes an experiment ID or the `Experiment` a builder returned; from an `Experiment`, the ID and arms come from the experiment, and a builder's default ID (`"frame"`, `"moments"`) refuses. `ExperimentArchive.register_frame` registers every experiment in a dataframe, one row per experiment with columns named as `register`'s keywords, and registers none when a row refuses; the refusal is the first refusing row's, and its context's `rows` lists every refusing row with its position, experiment ID, code and column. `register_frame(frame, replace=True)` corrects experiments already registered, one row each, as `register(..., replace=True)` would, with its refusals; an experiment not yet registered refuses `portfolio.archive.missing_entry` and a repeated row `portfolio.archive.duplicate_entry`. `ExperimentArchive.combine(program, store=store, summaries=table, ...)` returns the `SynthesisResult` for a program in one call, from its recorded runs, a table with one row of per-arm summaries per experiment (`n_*` with `mean_*` and `sd_*`, or `successes_*` for a 0/1 metric; optional `assigned_*` and `metric`), or both; with `store`, an experiment's run on record is preferred to its row, and without `store` rows are used. It refuses the set's own hazards, then every bad row at once, before reading any run; an experiment declaring CUPED with only a row is unavailable (`summary_not_adjusted`), one whose run was removed and that has no row keeps `run_not_added` with the removal's date and note, and one with neither is missing (`summary_missing`, whose context's `table_metrics` lists the metric names of the table's rows for it). Without `assigned_*`, the assignment check compares the analyzed counts with the registered planned counts or `planned_split`, so uneven drop-out can still withhold the interval; with neither, the assignment is not checked and a caution says so. `SynthesisResult.summary_rows` (`increment.synthesis.SummaryRows`) lists, for the session, the experiments computed from rows, those without assigned counts and the rows ignored for a run, and counts the rows that matched no experiment and metric; `to_frame()` shows the lists in a `summary_row` column and `synthesis_table` all of them below the table. See [combine from a summary table](guides/replication-synthesis.md#combine-from-a-summary-table) and [why no interval?](guides/replication-synthesis.md#why-no-interval). `portfolio.archive.duplicate_entry` messages now read "Found an existing …" instead of "The experiment archive already has …", so the same message fits a repeated table row; the code and context keys are unchanged. `replication_set`'s `metric` now defaults to the program's only metric, as `combine`'s does. `portfolio.archive.outcome_dependent_exclusion` now names `replication_set` and `corpus` with `selection="outcome_selected"` for inspection, and a new program version for combining again.
- `ExperimentArchive.program_report(store, intervention_class, *, metric, cutoff, selection, replications=())` returns `summarize_program`'s report from the archive as it stood at `cutoff`: every experiment of the class whose registration was available by then, each with the run pinned before the cutoff and not removed before it, and decision rows that include a decision derived from that run for each experiment with no decision, stop, exclusion or finding recorded by the cutoff, so a decision recorded later does not change the report. `ExperimentArchive.corpus(..., as_of=)` reads the same runs at a cutoff; without `as_of` it reads current runs. `ExperimentArchive.fit_prior`, `evaluate_prior` and `update_prior` build each phase's receipts from the runs on record at its deadline. `portfolio.archive.outcome_dependent_exclusion` now names the routes for each builder: `selection="outcome_selected"`, or for `corpus` an `as_of`, and for `program_report` a cutoff, no later than the earliest exclusion; see [learn across experiments](guides/learn-across-experiments.md).
- `SynthesisResult.to_frame()` returns a combined result as one frame: one row per experiment with its own 95% interval (not adjusted for multiple comparisons), weight, estimate without it and sampling inputs, then the combined and new-setting rows, each null value with its reason. `heterogeneity.i2`, `i2_lb` and `i2_ub` report I² and its 95% range by the rule breakouts use. See [combined experiment results](reference/result-fields.md#combined-experiment-results).
- `increment.tables.synthesis_table` shows each experiment's result next to the combined effect, with a forest plot and a plain-sentence note wherever a number is withheld; it needs the `tables` extra. `SynthesisResult.to_frame()` gives the same rows without it.
- Each saved result cell's `method_config_hash` now names the method that ran. It moves for four kinds of cell, so a `ResultsStore.history` series selected by it starts again at this release:
  - Every randomized scalar CUPED cell. Its hash, in the new `method_config_v2` format, covers the covariate and any `Method` setting changed from its default, so a field added to `Method` later at its default does not move it. Observational methods keep their `method_config` format. CUPED runs saved before this release must be rerun before their estimates can be combined.
  - `from_definitions` runs where a bare covariate, given for the whole call or for one metric, has the name of a covariate alias the experiment binds to a property or measure: the hash names the binding that was read.
  - Moments inputs that hold a metric without its covariate name, analyzed with a named scalar CUPED covariate: the hash names `Method.cuped()` without a covariate, because the input records no covariate name.
  - Exploratory metrics whose declared method differed from the default method of the same name: the hash names the declared method. For a method other than scalar CUPED, the series starts again for this reason alone.

  For scalar CUPED cells the series starts again once, with the first bullet. Multicovariate and observational cells move only under the alias bullet and the exploratory declared-method bullet.

  `EvidenceCapabilities` gains `merges_alias_overrides`, which declares that a source reads a bare CUPED covariate through the metric's covariate binding of the same name, so the cell's hash names that binding; when omitted it is true for definitions declarations and false otherwise.

- [Combine CUPED estimates](guides/replication-synthesis.md#combine-cuped-estimates) across experiments:
  - `Member(..., method=...)` declares the estimate an experiment contributes: `Method.unadjusted()`, the default, or scalar CUPED with one named covariate. `capture` takes only that estimate, and a set may mix both. Any other declared method refuses `synthesis.unsupported_evidence` when the member is built. See [which estimate each experiment contributes](guides/replication-synthesis.md#which-estimate-each-experiment-contributes).
  - A set that includes a CUPED estimate keeps its combined point, spread, weights and leave-one-out estimates. A CUPED experiment without equal registered planned counts, or with a covariate imbalance warning, is named in `qualifications` with reason `allocation_not_qualified` or `covariate_imbalance`, and the intervals are withheld.
  - `capture` refusal codes follow the cause. A run with a CUPED decision and an unadjusted sensitivity estimate, which refused `synthesis.identity_conflict`, now gives an unadjusted member that sensitivity estimate. A run whose estimates are not the declared method refuses `synthesis.target_mismatch`, including a CUPED decision without an unadjusted estimate (previously `synthesis.unsupported_evidence`, or `synthesis.identity_conflict` beside a CUPED sensitivity estimate) and an adjusted decision beside an unadjusted sensitivity estimate (previously `synthesis.identity_conflict`). A run whose estimates are none of them a whole-window mean comparison refuses `synthesis.unsupported_evidence`, however many there are (previously `synthesis.identity_conflict` for several). Each of these refusals carries `experiment_id`, `reason`, `metric`, `declared`, `covariate` and `run_method`, and its message gives the route forward.
  - The [learned prior](guides/priors-and-decisions.md#check-a-frozen-prior-on-later-experiments) uses only unadjusted decision estimates. A run that decided with CUPED or another adjusted method is left out of its checked profile, with a reason naming the run's estimator and cell role.
  - The `estimation.cuped.covariate_imbalance` warning is now raised, and kept on the result, when a balance statistic is past the float range on fixed-horizon and sequential CUPED analyses, where it was previously dropped; those statistics are null in its context.
- [Combine CUPED estimates from an archive](guides/replication-synthesis.md#combine-cuped-estimates-from-an-archive): archive file version 2 records each experiment's `methods`, the scalar CUPED estimate each metric contributes (`{}` when every metric is unadjusted). `ExperimentArchive.register(experiment, ...)` reads each program metric's decision method from the experiment's decision plan, declaring scalar CUPED with a named covariate on a mean analyzed at one fixed look without clustering or a percentile cap and leaving any other method or analysis unadjusted, and refuses a `methods=` entry it would not store with the code `records` would give: `synthesis.target_mismatch` for another method than the experiment decides with, `synthesis.unsupported_evidence` for an analysis synthesis cannot combine, and `synthesis.identity_conflict` for a metric the experiment does not analyze. `register(..., methods=...)` and `register_frame`'s `methods` column declare methods for an experiment registered by ID; a key that is not a program metric refuses `portfolio.archive.missing_entry`, and a method synthesis cannot combine refuses `synthesis.unsupported_evidence`. Once an experiment has had a run, changing its methods refuses `portfolio.archive.method_fixed`, and `add_program(..., replace=True)` cannot drop a metric an experiment declares. `add_run` refuses a run without an experiment's declared CUPED estimate with the code `records` would give, and records a run whose metric left unadjusted `records` will refuse, warning `portfolio.archive.run_method_mismatch`. The `synthesis.target_mismatch` route for a covariate the run did not name now includes the archive's routes.

- Sets that include a CUPED estimate get the exchangeable mean and new-effect intervals on both scales, [qualified by a calibration campaign](reference/validation-evidence.md#ev-replication-synthesis-cuped) with fully observed covariates and with 30% of units filled by `missing="zero"` or `"impute"`. Their results record `qualification_version="replication_v5"`. A result with an interval whose CUPED experiment fills its covariate carries the caution `synthesis.covariate_fill_share_unmeasured`, because a saved result does not record how many units were filled. See the [measured range](limitations.md#combined-intervals-with-cuped-estimates-are-measured-in-a-narrow-range).

- Conditions for combined replication intervals:
  - The common-effect interval is withheld on both scales (`interval_not_qualified`, reason `estimated_se_not_qualified`): on the percent scale it [covered 60%](reference/validation-evidence.md#ev-replication-synthesis) for a skewed metric with unequal arms. Combine with `model="exchangeable"` for an interval. Results without a CUPED estimate record `qualification_version="replication_v4"`; a saved result recording an earlier version, or a version other than the one its records call for, refuses `synthesis.invalid_wire` on `from_json`.
  - An experiment whose assignment check found an imbalance withholds only the combined intervals: the point, spread, weights and leave-one-out estimates stay, and `qualifications` names it with reason `assignment_check_failed`. `synthesis.assignment_integrity_failed` is no longer a synthesis reason; the program report keeps it.
  - An assignment that was not checked keeps the intervals and is named in the caution `synthesis.assignment_not_checked` (`experiment_ids`). The learned prior still admits only runs whose check ran and passed.
  - Planned counts are no longer required for an interval (`planned_arm_counts_missing` and `planned_arm_below_200` are removed); each arm still needs 200 observed units. A CUPED experiment needs equal registered planned counts.
  - `ExperimentArchive.combine(..., planned_split=...)` checks summary-table rows without registered planned counts against a planned (control, treatment) ratio, one for all or a mapping per experiment ID. See [combine from a summary table](guides/replication-synthesis.md#combine-from-a-summary-table).
  - Exchangeable mean and new-effect intervals have no limit on the number of experiments, on both scales and with CUPED estimates at equal groups. Both intervals were measured up to 1,000 on the difference scale without CUPED ([large sets](reference/validation-evidence.md#ev-replication-synthesis-large-k)), and the mean on the percent scale and with CUPED ([percent scale](reference/validation-evidence.md#ev-percent-scale)); a larger set carries the caution `synthesis.study_count_beyond_measured` (`k`, `k_measured`). The reason `study_count_outside_2_to_30` is removed.
  - `setting_effects` and `new_setting_independent_draw` on `ReplicationSet`, `ExperimentArchive.combine` and `ExperimentArchive.replication_set` default to `None`, not stated: an exchangeable set then gets both intervals, assuming roughly Normal setting effects and a new setting like a random draw from these, and carries the caution `synthesis.assumptions_defaulted` (`assumptions`). `"unspecified"` or `False` withholds the intervals as before, and `setting_effects_rationale` is optional. A learned prior's holdout set must still state `new_setting_independent_draw=True`. See [the guide](guides/replication-synthesis.md#register-the-comparisons-then-save-the-results).

- Replication synthesis combines experiments checked as they ran with sequential inference: a mean or conversion of the assigned population, unadjusted or with scalar CUPED, contributes the ordinary estimate at its last look, computed from the arm totals the run saved, with no rerun. `Replication.monitored` marks it, and the caution `synthesis.monitored` (`experiment_ids`) names it, as it does a summary-table row with the new `stopped_early=True` column. A program declared `one_fixed_look=False` no longer refuses `synthesis.unsupported_evidence`. `register(experiment)` now declares CUPED for such a mean or conversion. Ratio, triggered and uptake analyses still refuse, and the learned prior still refuses a monitored run with `synthesis.unsupported_evidence`. A saved result without a monitored experiment keeps its bytes. See [the guide](guides/replication-synthesis.md#which-estimate-each-experiment-contributes).

- Replication synthesis combines a conversion read at one fixed look, unadjusted or with scalar CUPED, as it does a mean: an unadjusted conversion contributes its difference with the Welch standard error and degrees of freedom, and `register(experiment)` declares CUPED for it. The learned prior still takes only means and refuses a conversion with `synthesis.unsupported_evidence`. An experiment checked as it ran that stopped before some assigned units' measurement windows ended contributes the units it analyzed and is named in the new caution `synthesis.unfinished_units` (`experiments`: `experiment_id`, `assigned`, `analyzed`); one analyzed at one fixed look is treated the same way when it was registered with `register(experiment)`, its run reads the metric with the registered measurement window and aggregation, and that aggregation is not `avg_event`; otherwise it withholds the combined estimate with `synthesis.incomplete_assigned_outcomes`, as it does for either kind when the estimate covers only units with an observed outcome. The archive's program report reads such a run the same way.

- Replication synthesis combines a mean whose outcome is [capped at fixed values](guides/replication-synthesis.md#outcomes-capped-at-a-fixed-value) (`Winsorization(upper_value=..., lower_value=...)`), unadjusted or with scalar CUPED, read once or checked as it ran; `register(experiment)` declares CUPED for it. `Replication.caps` keeps the caps, and a run checked as it ran now saves them on its result row as a run read once does. Experiments capped at different values, or capped and not capped, refuse `synthesis.target_mismatch` with each experiment's `caps` in the context; a summary-table row counts as not capped. A cap at a percentile still refuses `synthesis.unsupported_evidence`, now at capture rather than as an unavailable record. The learned prior still takes only uncapped means.

- Correct small relative mean effects that rounded to zero, paired effects that
  depended on row order, delayed-outcome differences that lost small gaps, and
  common-effect averages that lost small contributions when effects canceled.
- Saved synthesis rejects a nonempty pooled result if the saved inputs do not
  qualify. Observed portfolio comparisons retain the original assignment
  check alongside the measured results.
- Prediction checks preserve nanosecond ordering. Retention replay still
  returns the original decision, achieved power, and eligible simulations if
  the required sample size cannot be resolved.

- Analyze an additive interaction in a [randomized 2×2 experiment](guides/factorial-interactions.md)
  from assigned-unit outcomes. `increment.estimators.estimate_factorial_interaction`
  reports the difference of differences and an approximate Welch interval.
- Verify logged displays and count [ranking credit](guides/ranking-interleaving.md)
  for two rankers with `increment.estimators.estimate_ranking_credit`.
- [Check external predictions before CUPED](guides/check-cupac-predictions.md)
  with `increment.estimators.admit_predictions`. The checked scores are attached
  to the original assigned-unit frame for native mean and ratio analysis.
- [Estimate an experiment effect for a new population](guides/transport-experiment-effects.md)
  with `increment.estimators.transport_effect`. Its interval accounts for the
  target sample's mix as well as the trial effects.
- [Replay online discoveries](guides/replay-online-decisions.md) for a fixed
  registered program using original, independently retained e-values. This
  audits the recorded decisions; it does not generate evidence or launch tests.
- [Compare original experiment results with program decisions](guides/learn-across-experiments.md)
  using `increment.portfolio.summarize_program`. Compare original intervals
  and retain missing results without turning win counts into causal impact.
- [Compare treatment rules against benefit, harm, cost, and capacity limits](guides/constrained-policies.md).
  `increment.estimators.evaluate_constrained_policy` selects on one sample and tests
  the selected rule on another.
- [Analyze delayed outcomes](guides/delayed-outcomes.md) with
  `increment.estimators.estimate_delayed_outcome`. Compare expected time without
  an event through a fixed horizon, accounting for incomplete observation.
- [Replay a historical retention forecast](guides/replay-retention-planning.md)
  with `increment.workflows.replay_retention_plan`. Compare the original
  decision with native power and separate simulations.
- [Adjust a quantile with frozen predictions](guides/adjust-a-quantile.md) with
  `increment.estimators.estimate_adjusted_quantile`. Compare treatment and
  control quantiles without claiming a point that the thresholds cannot identify.

- `increment.portfolio.summarize_decisions` counts declared winners among all
  eligible and among completed experiments at a chosen cutoff. It reports
  observed launches separately and retains stopped, missing and inconclusive
  experiments. See [counting declared wins and launches](guides/portfolio-decisions.md).
- `increment.portfolio.compare_ship_rules` compares two ship cutoffs using
  the same scores and guardrail results available at the original decisions. See
  [comparing ship thresholds](guides/portfolio-decisions.md#compare-two-ship-thresholds-on-past-decisions).
- `increment.portfolio.measure_impact` compares original eligible randomized
  assignments on an additive outcome over one declared window. See
  [measuring program impact](guides/program-impact.md) for the difference
  between a bundle holdout and a randomized comparison of two decision policies.
- `increment.portfolio.observed_frontier` compares the observed effects of
  assigned alternatives on two or more metrics without inferring joint probabilities.
  See [comparing measured trade-offs](guides/portfolio-tradeoffs.md#compare-measured-trade-offs).
- `increment.portfolio.capture_joint` captures the run and paired summaries
  together. Use `paired.save(store)` to write the run and `paired.to_payload()`
  to export the summaries separately. `increment.portfolio.frontier` adds
  probabilities only for supported designs.
  See [requesting joint probabilities](guides/portfolio-tradeoffs.md#request-joint-probabilities).
- `increment.portfolio.EvidenceCorpus` keeps original experiment results and
  missing entries together. `increment.portfolio.estimate_trial_relationship`
  uses jointly captured metrics to separate within-experiment sampling noise
  from the observed association across experiments. See
  [comparing effects across experiments](guides/portfolio-tradeoffs.md#compare-effects-across-experiments).
- Additive effects for unadjusted mean outcomes preserve small differences at
  large common offsets by subtracting centered arm summaries before rounding.
- `increment.synthesis` combines independent repeats of a fixed-horizon
  randomized experiment. It saves each comparison's original sampling
  estimate, reports how the combined estimate changes when one experiment
  is left out, and keeps missing results visible.
  [Combine replications](guides/replication-synthesis.md).

- `increment.historical_prior` learns an effect prior from past estimates and
  their standard errors and updates it with a new experiment's estimate.
  Choose Normal or heavy-tailed Student-t true effects. The
  [prior guide](guides/priors-and-decisions.md#historical-evidence-predict-the-next-true-effect)
  shows the workflow and explains when experiments are comparable.
  The optional archived-run workflow checks a frozen Normal prior on later
  experiments and estimates the number of true wins in its training cohort.

- `increment.estimators.RelativeLiftPrior` explicitly declares a Normal,
  zero-centered Student-t, or Normal-mixture distribution on fractional
  relative lift. Eligible randomized fixed-horizon results use a direct
  relative Normal working likelihood, retain unrestricted support and report
  the posterior median separately from unchanged sampling inference.
  Existing unwrapped prior meanings and encodings are unchanged. Relative
  model/state and independent query-unavailability reasons survive result,
  breakout, daily, JSON, frame and table replay. The
  [prior guide](guides/priors-and-decisions.md) explains units, historical
  prediction, approximation limits and unchanged method restrictions.

- Normal-mixture updates preserve finite answers when squared input scales
  overflow. Expected-loss arithmetic also retains resolvable small tails.
  These numerical corrections can change previously inaccurate answers;
  distribution families, component order and ordinary sampling inference
  are unchanged.

- Dashboard preparation consolidates repeated ratio cautions into one
  `dashboard.statistical_cautions` warning. Affected results retain expandable
  **Diagnostics** with their dates, segments, arms and sample sizes; clean
  headline rows do not inherit cautions from other views. Denominator-skew
  advisories retain structured arm diagnostics and use qualified heuristic
  wording instead of asserting undercoverage. Estimates, intervals, unrelated
  warnings and Python warnings-as-errors behavior are unchanged.


- Dashboard Readout, Explore, and Report tables omit the **Result** column;
  `readout_table()` and the analysis notebooks keep it by default. Dashboard
  caveat markers now sit beside the affected relative or absolute lift. Plot
  colors, detailed outcomes, CSV, and saved evidence are unchanged.
- Breakout and daily result rows now preserve optional `preferred_direction`
  metadata through projections and saved-result round trips. Declared favorable
  findings receive the same green Result label as whole-experiment findings.
  Older rows without this metadata remain readable and neutral. Existing source
  IDs are preserved for otherwise identical inputs.
- Dashboard diagnostic details and time-series cells keep segment labels as
  literal text instead of interpreting them as links. Diagnostic values, plots
  and captured evidence are unchanged.
- Routine numerical assumptions no longer add **Result** markers or table
  footnotes in native tables, notebooks, Readout, Explore, or Report. The metric
  inspector keeps each result's recorded numerical assumption and captured
  counts in a collapsed **Advanced calculation record**, separate from ordinary
  policy details. Result-specific notes, reliability caveats, errors, and
  missing-evidence disclosures remain visible. Estimates, verdicts, raw evidence,
  and saved result formats are unchanged.

- Fixed-horizon Bonferroni breakout tables no longer show **Unavailable** merely
  because they have no separate discovery verdict. Results use the test of each
  already-adjusted interval; estimates, confidence levels and test outcomes are
  unchanged. Caveat footnotes no longer repeat an “Affected” row list: Result
  markers identify the applicable rows.

- Readout caveats now use numbered **Result** markers and attributed notes
  beneath the table instead of a **Qualification** column saying “Qualified.”
  Notes survive native `.gt()` rendering, notebook display, table customization,
  dashboard column filtering, and Report printing. Shared caveats appear once;
  metric inspectors retain per-result explanations and technical details.
  Estimates, verdicts, CSV fields, and saved result formats are unchanged.

- Readout tables and dashboard result colors now follow one **Result** status:
  recorded family selection when applicable, otherwise the comparison's own
  test. Separate **Discovery** and **Significant** headline columns are replaced
  by that status; the original verdicts remain in result data and details.
  A one-sided safety guardrail shows **Guardrail passed** or **Inconclusive**;
  failing to establish safety does not produce a red harm verdict. Estimates,
  intervals, test procedures, and saved result formats are unchanged.

- Dashboard whole-experiment time series show all primary, secondary and
  guardrail metrics together, with selected added metrics labeled exploratory.
  Relative lift and daily/cumulative absolute values retain each metric's
  units, uncertainty and unavailable reasons; absolute values overlay both arms.
  The example's experiment selector follows the dashboard's light/dark palette.

- Summary SQL previews organize the warehouse calculation into named stages
  for unit measurements, analysis rows, group references and centered moments.
  Public signatures, result columns, eligibility rules and statistical
  calculations are unchanged. Generated stage names are presentation details;
  the executable preview does not promise a particular warehouse execution plan.

- Warehouse summaries preserve exact zero variance for constant input groups.
  Nonconstant neighboring values retain their positive variance; no minimum
  variance threshold is introduced. This corrects availability that could
  depend on aggregate order. The numerical reference remains
  `tests/fixtures/parity_baseline.json`; ordinary estimates retain their
  existing tolerances.
- Supported whole-window, breakout, daily/as-of, triggered, and registered
  analyses retain their existing behavior. Source declarations and provider
  adapters own differences in available evidence; unsupported requests keep
  their existing refusals. Estimator behavior and numeric baselines are
  unchanged.
- `runnable()` honors a saved source's support for quantiles with an outcome
  window in breakout views. An unsupported window reports
  `frame.metric.window_days_supported`, matching execution before data is read.
- Daily views honor a custom provider's declared day-level access even when
  its aggregate data lists only a total.
- A failed custom-provider CUPED fit no longer prevents a valid comparison
  method from using available unit-level data. The failed method retains its
  original reason.
- Saved experiments retain triggered analyses for legacy custom providers that
  offer triggered moments. Explicitly disabling triggered support still refuses
  before data is read.
- Unclustered triggered analyses accept a custom provider's declared unit counts
  when assignment counts are unavailable. Clustered analyses still require counts
  at the randomization grain.
- Fresh warehouse and demo installations keep SQLGlot in the verified
  `>=30.14,<30.18` range. Newer releases, including 30.33.0, generate invalid
  SQL when Ibis 12 creates a DuckDB table from Arrow data.
- Unavailable CUPED results contribute their fit identity and structured reason
  to readout snapshot identity. Changing that evidence no longer reuses an
  identity; valid comparison-method estimates are unchanged.
- Clustered daily/as-of requests honor custom-provider support declarations
  even when cluster metadata is supplied without an experiment definition.
  Older declarations retain their existing early refusals.
- Saved daily/as-of metric definitions now agree between `runnable()` and
  execution. Providers can answer these requests through their moments operation
  without creating an exploratory sibling; `exploratory_metrics=` still requires
  separately declared support.
- Missing-breakout refusals retain their full structured context in `runnable()`
  and `run`, including the original guidance for declaring breakouts.
- `runnable()` retains daily quantile refusals for saved artifacts when another
  validation check also refuses; execution's reason is no longer omitted.
- `View.breakout(segment, *, population="assigned", metrics=())` accepts an
  optional tuple of registered metric definitions. An empty tuple selects the
  experiment's metrics. Save or log a selective breakout alongside the complete
  overall primary and guardrail decision in the same `run`. Global incomplete
  metric selections and selective breakouts without that overall decision
  still refuse before acquisition or writes. Both stores preserve the scoped
  family evidence and unavailable cells; no saved-format migration is needed.
- Fixed-horizon randomized breakouts use each declared metric's margin and
  alternative where the existing estimator supports that hypothesis. They
  remain exploratory: nominal alpha and count-based correction are unchanged,
  not replaced by headline primary allocation. Previously ignored one-sided
  zero-null alternatives are now honored; this can change p-values, selection
  and other members' corrected intervals in the same family. Unsupported
  encouragement and multi-covariate CUPED margins retain their refusal.
  Absolute-margin segments retain valid additive inference at zero or negative
  arm means. When both arms are constant, mean-based inference instead reports
  `estimation.engine.lift_guard` with reason `"zero_variance"`, irrespective of
  their means; the unavailable cell remains a family non-rejection.
- Frame capture and compliance cutoffs share the panel's time-axis validation.
  Ambiguous empty pandas calendar columns can use their declared exposure
  column or calendar construction cutoff; explicitly typed label columns stay
  labels. Integer elapsed-day predicates do not wrap, and eligibility counts
  retain exact coordinate ordering.
  Construction keeps `source.panel.observation_end`; sequential capture keeps
  `sequential.source.invalid` and its existing context. Invalid panel compliance
  cutoffs now use `source.panel.as_of` with `value`, `axis_kind` and `issue`;
  summary-frame compliance retains `source.frame.compliance_asof`.
- Exact dataframe reductions use bounded scratch space and a value-checked
  integer path without changing dataframe snapshot identities or rounded-once
  sums. Warehouse censor diagnostics count the enrolled population before dense
  event joins, preserving the warning and maturity counts.
- Compatible warehouse-backed count, mean and ratio metrics reuse source
  reductions across whole-window and time-series results. Each request keeps
  its own observation window, eligible units and completion rules. Requests
  that cannot share work retain their existing paths; custom readers do not
  need a new interface. This does not promise one query for every analysis.
- Preparing large dashboards checks result identity without repeatedly scanning
  every result. Existing result identities, ordering and numerical values are unchanged.
- Explore lift charts group compatible breakout and arm series in one table.
  Shading covers finite confidence intervals; open sides are not drawn as
  separate lines or invented bands. Exact latest values, available bounds and
  attributed qualifications expand together, including when a point estimate
  is unavailable. Labels remain literal, and multi-metric plots retain visible
  identities. Confidence levels near 0% or 100% retain their precision; when a
  stored level rounds to 100%, its positive noncoverage budget remains explicit.
  Timestamps with UTC offsets retain their actual spacing and ordering,
  including repeated local clock times. Exported pages still allow previously
  unopened chart selections without a data source.
- Flat readout rows and dashboard CSVs add nullable `coverage_alpha`, the stored
  noncoverage budget of the retained interval. This preserves the interval's
  own budget through flattening, including when `level` rounds to `1.0`; it does
  not substitute a family or decision allocation. Existing fields retain their meanings.
- Individual result rows display relative effects in percent and absolute
  effects in native units. Unbounded endpoints remain open; undefined endpoints
  remain unavailable rather than becoming infinite. Large finite effects stay
  finite in the display, and extreme standard-error diagnostics use compact
  formatting. Estimate numeric fields and model serialization are unchanged.
- HTML readouts and dashboard summaries display supported fixed-horizon,
  one-sided guardrails as the relevant safety bound, with the corresponding
  one-sided confidence level. A central 90% interval can therefore display as a
  95% one-sided bound without changing its finite endpoint. Additive effects
  retain their own confidence labels where needed. Stored estimates, raw rows,
  CSV, p-values and decisions are unchanged; dashboard tables still omit Result.
  The CUPED example compares estimated variance using absolute standard errors,
  not relative-lift interval widths, and labels sampling confidence correctly.

### Earlier release notes

See the [release history archive](reference/release-history.md#earlier-release-notes)
for earlier prerelease changes, including superseded APIs. New release notes
continue in [GitHub releases](https://github.com/kylejcaron/increment/releases).

### Migrating from `Analysis`

Every removed `Analysis` member, every public name moved since, and every renamed
option has one replacement. In the table, `experiment, reader` is the pair a
builder returns, `workflows`, `query`, `artifacts`, `estimators` and `dashboard`
are the `increment.*` namespaces of those names, and parameters not shown keep
their names, defaults and refusals.

| Removed call | Replacement |
|---|---|
| `Analysis(experiment_name, definitions_path, con, ...)`, `Analysis.from_definitions(experiment_name, definitions_path, con, ...)` | `experiment, reader = from_definitions(definitions_path, con, experiment_name=..., ...)`; the path comes first and the name is a keyword |
| `Analysis.from_unit_summary(frame, ...)`, `increment.builders.from_unit_summary(frame, ...)` | `from_frame(frame, shape="summary", ...)` |
| `Analysis.from_unit_panel(frame, ...)`, `increment.builders.from_unit_panel(frame, ...)` | `from_frame(frame, shape="panel", ...)` |
| `Analysis.from_unit_day_artifact(store, ref, expected_context=..., ...)` | `from_unit_day_artifact(store, ref, expected_context=..., ...)` |
| `Analysis.from_moments(rows, ...)` | `from_moments(rows, ...)` |
| `Analysis.from_switchback_panel(frame, ...)` | `from_switchback_frame(frame, ...)` |
| `with analysis:`, `analysis.close()` | `with reader:`, `reader.close()`; neither closes a connection you supplied |
| `reader.run_experiment(experiment, provider, ...)`, `reader.resolve(...)`, `reader.verify(...)`, `reader.validate_experiment(experiment)` | `run(experiment, reader, ...)`, which checks the experiment against the reader and verifies its source declarations before reading |
| `reader.binding` and the source, plan, design and metrics it held | `reader.experiment`, and the `workflows`, `query`, `artifacts` and `estimators` functions taking `(experiment, reader)`, such as `workflows.metrics`, `workflows.compiled_decision_plan` and `workflows.experiment_definition` |
| `reader.catalog_writer(experiment)` | `run(experiment, reader)` on a connected `from_definitions` pair, which records the offline catalog |
| reading through a reader after `close()` or its `with` block | build a new pair with the builder that returned it; a closed reader refuses with `kernel.run.reader_closed` |
| `analysis.run(**options)` | `run(experiment, reader, **options).readout()`, the same `LiftEstimates` or `ContrastResults` |
| `analysis.run(population="triggered")` | `view = View.overall(population="triggered")`, then `run(experiment.with_views(view), reader, views=(view,)).readout(view)`; omit `views=` to read the builder's assigned view beside it |
| `analysis.run(store=store)` | `run(experiment, reader, results_store=store)`; `decision_log=` and `run_id=` are checked before any read |
| `run(analysis, registration, compiled_plan, *, experiment_id=..., analysis_spec_hash=..., execution_identity_hash=..., run_id=..., ...)` | `run(experiment, reader, run_id=..., results_store=..., decision_log=..., ...)`; the experiment supplies its registration and identities |
| `analysis.run_breakout(...)` | `View.breakout(segment)`; `segment=(BreakoutIdentity(property, source), ...)` selects declared breakouts, and `()` selects all |
| `analysis.run_daily(dimension=property, ...)` | `View.daily(values=True, segment=(BreakoutIdentity(property, None),))` |
| `analysis.run_daily_lift(dimension=property, ...)` | `View.daily(segment=(BreakoutIdentity(property, None),))` |
| `analysis.run_asof(completed_windows_only=flag, ...)` | `View.asof(values=True, completion_policy=flag)` |
| `analysis.run_asof_lift(completed_windows_only=flag, ...)` | `View.asof(completion_policy=flag)` |
| `population=` on a day-axis or breakout method | `population=` on `View.daily`, `View.asof` or `View.breakout` |
| `increment.readouts.run_scoped(analysis, ...)` | `declared = {view.hash() for view in experiment.views}` and `added = [view for view in views if view.hash() not in declared]`, then `run(experiment.with_views(*added) if added else experiment, reader, views=views)`: one capture of the data serves every selected view; `with_views` refuses a view the experiment already declares, such as the builder's `View.overall()` |
| `analysis.materialize()`, `analysis.materialize().run()` | `workflows.materialize(experiment, reader)`, then `run(experiment, reader)` |
| `analysis.export(path)` | `workflows.export_moments(experiment, reader, path)` |
| `analysis.experiment` | `workflows.experiment_definition(experiment, reader)`, the semantic declaration |
| `analysis.metrics`, `analysis.compiled_decision_plan`, `analysis.available_metrics` | `workflows.metrics(...)`, `workflows.compiled_decision_plan(...)`, `workflows.available_metrics(...)`, each taking `(experiment, reader)` |
| `analysis.unit_counts()`, `srm(...)`, `trigger_rates()`, `allocation_history(...)`, `health_check(...)`, `assignment_diagnostic()`, `planning_baseline(metric)`, `breakout_summaries(...)`, `factor_summaries()`, `capture_sequential(...)`, `sequential_snapshot(...)` | `workflows.<name>(experiment, reader, ...)` with the same remaining parameters |
| `analysis.artifact_context` | `artifacts.artifact_context(experiment, reader)` |
| `analysis.publish_unit_day_artifact(store, ...)` | `artifacts.publish_unit_day_artifact(experiment, reader, store, ...)` |
| `analysis.build_panel_for_metric(...)`, `panel_sql(...)`, `summary_sql(...)` | `query.<name>(experiment, reader, ...)` |
| `analysis.estimate_cate(...)`, `validate_cate(...)`, `targeting_rule(...)`, `select_targeting_rule(...)`, `sitewide(...)` | `estimators.<name>(experiment, reader, ...)` |
| `analysis.dashboard_snapshot(...)`, `dashboard_breakout_reads(...)`, `dashboard_group_data(...)` | `dashboard.prepare_dashboard(experiment, reader, config=...)` captures the headline, group data and Explore reads once; `load_explore(experiment, snapshot=...)` and `render_dashboard(experiment, snapshot=...)` read the snapshot |
| `increment.analysis.fit_predeclared_adjustment` | `estimators.fit_predeclared_adjustment` |
| `increment.Resolver`, `increment.BoundResolver` | `increment.evidence.Resolver`, `increment.evidence.BoundResolver`, under the same names |
| `resolver=` on `run` and on every function that reads data | `reader=`; positional calls are unchanged |
| `MetricSpec(missing="drop")` | `MetricSpec(missing="skip")`, the same computation; the rows' `population` names the units each group observed |
| `increment.Scope` | `increment.View` |
| `Scope.run(population=...)` | `View.overall(population=...)` |
| `experiment.scopes`, `Experiment(..., scopes=...)` | `experiment.views`, `Experiment(..., views=...)`; saved JSON keeps its `"scopes"` key |
| `experiment.with_views(*scopes)`, which replaced the declared views | `experiment.with_views(*views)`, which adds after the declared views: omit a view already declared, such as the builder's `View.overall()`, and pass `views=` to `run` to execute only some of them |
| `result.readout(scope=...)` | `result.readout(view=...)`; positional calls are unchanged |

Readout options such as `decision_method`, `prior`, `metrics`, `estimands`,
`exploratory_metrics` and `coherence` are `run` keywords and apply to every
selected view. A view's population, breakout selection and completed-window
gate belong to its `View`. One `run` reads every declared view from one
capture, so the daily, as-of and whole-window rows agree on the data they
describe. Daily and as-of views on a panel need its `exposure_date=` column;
here every unit was exposed on the first day:

```python
import polars as pl

import increment
from increment.evidence import BreakoutIdentity

panel = pl.DataFrame(
    {
        "user_id": [f"u{index}" for index in range(8)] * 2,
        "variant": ["control", "treatment"] * 8,
        "day": ["2025-01-01"] * 8 + ["2025-01-02"] * 8,
        "exposed_on": ["2025-01-01"] * 16,
        "country": ["US", "US", "GB", "GB"] * 4,
        "revenue": [float(index % 5) for index in range(16)],
    }
)
experiment, reader = increment.from_frame(
    panel,
    shape="panel",
    unit="user_id",
    group="variant",
    date="day",
    exposure_date="exposed_on",
    control="control",
    metrics={"revenue": "mean"},
    breakouts=["country"],
)
whole = increment.View.overall()
daily_by_country = increment.View.daily(values=True, segment=(BreakoutIdentity("country", None),))
asof_lift = increment.View.asof()
result = increment.run(experiment.with_views(daily_by_country, asof_lift), reader)
estimates = result.readout(whole)  # was analysis.run()
values = result.readout(daily_by_country)  # was analysis.run_daily(dimension="country")
trend = result.readout(asof_lift)  # was analysis.run_asof_lift()
```

### Machine-readable contracts

- A refusal code always keeps its meaning. Message text may change; branch on
  `.code` and context fields.
- Retired codes remain in `increment.errors.RETIRED_CODES`, mapped to a
  replacement, replacement tuple, or `None` if there is no replacement. For
  example, `estimation.binomial.arm_too_large_for_exact_enumeration` maps to
  `estimation.binomial.finite_sample_arm_ceiling_exceeded`. Retirement is a
  contract change listed in the release notes.
- Preserve numeric nulls and their reason, guarantee, and reference metadata.
  Dropping these changes what a result claims.
- Removing a result field or changing its type requires a migration notice.

### Persisted formats

Persisted files use versioned formats; they are not upgraded silently. Re-export
legacy artifacts from trusted definitions. The [saved-format table](reference/saved-formats.md)
lists the version each writer produces and the versions each reader accepts. The
details below document supported moments, artifact, and checkpoint formats.

### Portable result cells

Decoders accept saved metadata cells in either the previous source-snapshot-first
order or the current population-first order, and normalize reopened metadata to
the current order.

Serialize the collection and reopen it with its dedicated decoder:

```python
import polars as pl

import increment
from increment.results import ReadoutResults

frame = pl.DataFrame(
    {
        "unit": ["c0", "c1", "t0", "t1"],
        "arm": ["control", "control", "treatment", "treatment"],
        "revenue": [1.0, 2.0, 1.5, 2.5],
    }
)
experiment, reader = increment.from_frame(
    frame,
    shape="summary",
    unit="unit",
    group="arm",
    design=increment.Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
    ),
    metrics=[increment.MetricSpec(name="revenue", type="mean")],
)
rows = increment.run(experiment, reader).readout()
payload = rows.model_dump_json()
restored = ReadoutResults.model_validate_json(payload)
```

This preserves the rows and collection-level metadata. A row or collection JSON
payload is distinct from a portable `ResultCell` payload; use the envelope
format below when you need per-cell operation metadata, summaries, or Arrow
interchange.

For portable cells, use `ResultCell` and `AnalysisEnvelope` from
`increment.results`. `ResultCell.to_payload()` / `from_payload()` read
and write JSON-compatible cells; `ResultCell.to_arrow()` / `from_arrow()` read
and write Arrow tables. The matching envelope methods also preserve collection
metadata.

Estimated result collections expose `as_cells()`: this includes run readouts,
`BreakoutEstimates`, `DailyLiftEstimates`, `DailyMetricValues`, and
`ContrastResults`. Individual report objects expose `as_cell()`, including
`CateResult`, `CateValidation`, `TargetingRule`, `TargetingSelection`, and
`ConfoundingSensitivity`.
Store identity is based on the capture (`source_snapshot_id`) and analysis
specification, not on equality of `source_content_digest`. The content digest
records exact canonical estimation inputs as provenance; it is not a store
deduplication key. Moment-row metadata such as `experiment_id` is excluded,
but a user-data column with that name remains part of the evidence.

Different constructors or aggregation orders can produce numerically equivalent
moments with slightly different floating-point representations, and therefore
different exact hashes. Compare estimates and intervals at the numerical
tolerance appropriate to the quantity, not by content-hash equality. The digest
does not round evidence or promise universal cross-constructor equality.

The Arrow `se` column in portable cells, envelopes, and run history uses the
estimator's native uncertainty scale: `log_se` for log-scale relative lift and
`abs_se` when no log-scale standard error is retained. It is not a standard
error on the displayed relative lift (`exp(log_mean) - 1`).

Continuing with the `rows` collection created above, save and reopen an
envelope to render its table or text report:

```python
import json

import increment
from increment.results import AnalysisEnvelope, ResultCell
from increment.tables import readout_table

cells: tuple[ResultCell, ...] = tuple(rows.as_cells())
envelope = AnalysisEnvelope(cells, rows.metadata)
saved = json.dumps(envelope.to_payload())
reopened = AnalysisEnvelope.from_payload(json.loads(saved))
table = readout_table(reopened)
brief = increment.render(reopened)
```

Version-2 cells also cover breakout rows, daily/as-of lift and absolute metric
values, switchback contrasts, honest CATE and targeting reports, and sensitivity
reports. These rows preserve typed report data and identity; their retained
payloads do not recreate fit state or grant portable inference operations.
Check each cell's `supports` before requesting an operation. Raw source outcomes
are not retained: cells that would carry raw outcomes preserve identity and the
reason without serializing those outcomes. The envelope retains no live analysis
or fit object.

`relevel(cell, alpha=...)` is available only for supported retained `t`
intervals, at the same or a lower alpha than already stored; it can preserve or
widen the interval, but cannot narrow it. Directional intervals with an open
endpoint are not relevelable. Requests that would narrow an interval refuse
with `results.operation.alpha_above_allocation`. This cell operation is
separate from `LiftEstimate.reintervalize(alpha)`, which rebuilds from the
retained row but refuses requests above the row's registered plan or selected
family allocation with `results.operation.alpha_above_allocation`. Register a
new alpha in the analysis plan and rerun rather than widening an existing result.
For multiplicity correction, pass retained lift rows to
`select_exploratory_family()`; it derives the family cutoff and returns corrected
estimates.

Choose the format by what must survive. `ReadoutResults.model_dump_json()` keeps
the typed readout collection and its collection metadata. `AnalysisEnvelope` and
`ResultCell` provide portable per-cell summaries, supported operations,
rendering, and Arrow interchange. A persisted execution belongs in
`ResultsStore`: its `Run` keeps the cells alongside execution identity, plan,
and manifest metadata in Arrow-backed storage. These formats serve different
lifecycles; none substitutes for live analysis or fit state.

See the [retained-state inventory](development/retained-state.md) for
construction details and operation limits.



!!! warning "A checkpoint belongs to one monitoring process"
    Do not restart monitoring and spend alpha again: retain the old checkpoint
    or register a defensible new protocol.

??? info "Statistical and wire-format details"
    **Moments cubes.** `increment.workflows.export_moments(experiment, reader, path)` stamps each row with `moments_format`;
    `from_moments` reads it. Formats vary by writer:

    | Format | Written by | Read by `from_moments` |
    |---|---|---|
    | 13 | Fixed-horizon `export_moments` when method-scoped CUPED evidence is needed: scalar families, categorical cells, or fitted continuous/mixed multicovariate QR state | Yes |
    | 12 | Fixed-horizon `export_moments`; source identity, exact counts, ratio denominator third moment `cden3` | Yes |
    | 11 | Prior fixed-horizon export; source identity and exact counts | Yes; ratio denominator-skew coverage is unavailable |
    | 10 | Earlier fixed-horizon export or current sequential checkpoint export | Yes; fixed-horizon ratio denominator-skew coverage is unavailable |
    | 9 | Prior sequential checkpoint export | Yes |
    | Below 9 | No longer written | Refused: `moments.format.unsupported_legacy` |
    | Above 13 | Not written by this release | Refused: `moments.format.unsupported_future` |

    A cube must use one format (`moments.format.mixed`) and have no duplicate
    `(metric, group_id)` rows (`moments.rows.duplicate`). Fixed and sequential
    records use typed envelopes. Formats 10 and 11 fixed-horizon cubes and
    format 9 sequential cubes remain readable. Every row below format 9 is
    refused before a plan is read, including sequential format 8. A sequential
    checkpoint stamped older than the supported format is refused with
    `sequential.continuation.legacy`. Re-export from trusted definitions or use
    the release that wrote the file; formats are never silently upgraded.

    Historical fixed-horizon format 10 does not synthesize missing
    `assignment_counts`; operations that require those counts refuse with
    `source.moments.assignment_counts`. Its rows remain distinct from typed
    sequential format-10 checkpoints. A format-12 ratio
    row without `cden3` is refused with
    `moments.denominator_third_moment_missing`. Formats 10 and 11 have no
    `cden3`; their lift rows mark denominator-skew coverage unavailable, not
    passed.

    Fixed formats 11, 12, and 13 and sequential format 10 carry source identity.
    `from_moments` restores it rather than using the replay object's default
    study name. Snapshot identity also binds the canonical request, pinned
    evidence, and integer sufficient statistics—not floating aggregates.
    Fixed format 10 and sequential format 9 lack source identity; format 11
    may omit it. Replay identity for these cubes is namespaced by legacy format
    and study ID because provenance is unrecoverable. `source_identity` is
    self-asserted, not authenticated.

    Every ordinary row needs integer `n >= 1` and, if present, integer
    `0 <= successes <= n`. Import and export refuse invalid values, including
    unselected rows, with `moments.count_out_of_range`. Counts remain integers;
    floating centered moments only check count agreement and cannot recover
    counts. Keep count columns integer when storing or merging partitions.

    For per-arm summaries, call
    `moments_from_summaries(rows, metrics=..., control=..., study_id=..., assignment_counts=...)`
    and pass its rows to `from_moments`. It accepts strict mean rows
    (`group_id`, `metric`, `n >= 2`, `mean`, ddof=1 `var`) and conversion rows
    (`group_id`, `metric`, `n`, exact integer `successes`). Extra fields are
    refused with `moments.summaries.invalid`. Without `assignment_counts`,
    `workflows.unit_counts` and health allocation checks refuse with
    `source.moments.assignment_counts`; `workflows.srm` does too once a target
    allocation is declared, and refuses with an `integrity.allocation_*` code
    before that. For ratios and richer summaries, use `from_frame(..., shape="summary")`.

    `LiftEstimate`, `BreakoutEstimate`, `DailyLiftEstimate`, `DailyMetricValue` and
    `ContrastResult` carry `metric_type`: the declared `Metric.type` of the row's metric
    (`mean`, `conversion`, `retention`, `ratio`, `total`, `active` or `quantile`), stamped
    by every `run` view and carried through saved results and frame exports. It is
    `None` when the type is unknown: rows built directly by the low-level estimators, the
    design-level compliance row, and results saved before the field existed.

    `LiftEstimate`, `BreakoutEstimate`, `DailyLiftEstimate` and `ContrastResult` carry
    `metric_type`: the declared `Metric.type` of the row's metric (`mean`, `conversion`,
    `retention`, `ratio`, `total`, `active` or `quantile`), stamped by every `run` view
    and carried through saved results and frame exports. It is `None` when the
    type is unknown: rows built directly by the low-level estimators, the design-level
    compliance row, and results saved before the field existed.

    **Site-volume coverage ends at `end`.** An experiment that declares
    `observation_end` after `end` now publishes site-volume coverage through `end`,
    the window its rows and the estimand use, instead of through `observation_end`.
    Its context and site-volume extension digests change, so republish such
    artifacts. Experiments whose `observation_end` is not on a later local day than
    `end` are byte-identical.

    **Unit-day artifacts.** Artifact context format 2 is the only supported
    format. It contains no source SQL; source recipes use domain-tagged SHA-256
    digests. Opening or publishing format 1 is refused with
    `artifact.format.unsupported`, naming the received and supported versions.
    Republish from trusted definitions; existing format-1 manifests still
    contain their original SQL. See [Canonical unit-day artifacts](guides/data-model.md#canonical-unit-day-artifacts).

    publications use digest format 4 and verify it with the SQL codec on
    DuckDB, PostgreSQL, Snowflake, and BigQuery. Format 2 remains a
    verify-only codec for existing DuckDB relations. Relations stored with
    digest formats 1 or 3 cannot be adopted on a route without a warehouse-side
    verifier; they refuse before unit transfer with
    `query.session.warehouse_artifact.verification_unavailable`.
    Republish from trusted definitions with warehouse-side integrity enabled;
    never relabel a stored digest.

    **Republish and re-register after window-day and label fixes.** Artifact
    context binds `window_days`, the boundary-local day of each declared window
    edge. Contexts missing it are refused with `artifact.context.mismatch`
    before any manifest, relation, or pin is used; republish from trusted
    definitions. Older native sequential registrations bind a different source
    recipe and are refused with `sequential.source.invalid`; register again.
    Frame registrations are unaffected. Older artifacts label Boolean
    breakouts and factors `True`/`False`; republishing uses
    `true`/`false`/`__null__`.

    **Names added in this release.** `increment.semantics.models.local_day`,
    `window_days`, `Experiment.start_day`, `Experiment.end_day`,
    `Experiment.observation_horizon_day`,
    `increment.query.artifact_contract.open_trusted_manifest_snapshot`,
    `WarehouseArtifactStore.abandon_generation(artifact_id, generation_id)`,
    and the `roles=` argument of `increment.estimators.impute.pooled_mean`. The abandon
    call durably hides a generation even if no manifest row exists and is safe
    to repeat. `pooled_mean` without `roles=` still fills but warns with
    `impute.pooled_mean_role_undeclared`.

    `LiftEstimate`, `BreakoutEstimate`, and `DailyLiftEstimate` expose read-only
    `reason` from persisted coded-cell failure fields: the context reason, or
    otherwise the failure code. It does not combine other sampling or interval
    reasons.

    **Site-volume coverage ends at `end`.** If `observation_end` is later than
    `end`, coverage now ends at `end`, matching the rows and estimand. This
    changes context and extension digests; republish affected artifacts.
    Experiments whose observation end is on or before `end`'s local day remain
    byte-identical.

    **New refusal codes.** `query.session.warehouse_artifact.publication_cleanup_incomplete`
    (relations could not be dropped before the manifest insert began) and
    `query.session.warehouse_artifact.publication_state_unknown` (cleanup was
    incomplete after it began: the tombstone could not be written, or relation
    erasure failed after it was) are raised when a publication block exits normally
    without a manifest and cleanup could not finish. Propagating errors are
    re-raised unchanged with a note. Both codes include qualified relation names
    and recovery steps.

    **Sequential checkpoints and segment labels.** A checkpoint belongs to one
    monitoring process; never relabel or rehash it. Frame segment labels use
    `true`/`false` for Booleans and `__null__` for missing values. Older
    checkpoints still replay, but continuing them with canonical source labels
    is refused with `sequential.continuation.rewrite`. Do not restart monitoring
    and spend alpha again: retain the old checkpoint or register a defensible
    new protocol. See [Sequential inference](guides/sequential-inference.md).

    **Triggered chains in sequential checkpoints.** A checkpoint captured with
    a declared trigger contains a nested triggered `SequentialSnapshot`, with
    its own registration, records, states, and `prefix_id`. Optional
    `SequentialRegistration.population`, `SequentialCheckpoint.population`,
    `InferenceSpec.triggered_registration`, and compiled-plan
    `triggered_registration` fields are omitted when unused. The derived
    registration is not added to the hashed artifact context. Existing assigned
    record, prefix, and checkpoint identities do not change; older checkpoints,
    registrations, exports, and artifact contexts replay as before. Older
    artifacts derive the same registration when opened. A checkpoint without
    a triggered chain remains assigned-only; backfilling one is refused with
    `sequential.continuation.legacy`.

    **Frame labels and shared schedules.** Noncanonical segment labels in
    frame registrations now use canonical labels instead of producing
    `missing_arm`. Implausibly lopsided shared schedules declared as unit-cycle
    orders are refused before statistics are built, with
    `source.frame.switchback.schedule` and reason `implausible_realized_split`.

    **Encodings are format-specific.** Each format defines its aliases, tuple
    encoding, collection order, duplicate handling, and runtime-only values.
    There is no general guarantee that a value is "JSON compatible."

### Hashes and pickle

A digest shows that bytes match the hashed encoding. It does not identify the
writer, establish statistical validity, or hide guessable secrets. For
artifacts, authenticity depends on the caller-pinned reference and store
authorization.

Moments files, JSON, and artifacts are the portable interchange formats.
Python pickle is only for trusted objects you produced; it has no cross-release
interchange guarantee. Never unpickle untrusted data.

### `TabularPolicy` persistence

`TabularPolicy` accepts any hashable context key, but JSON round-trips only
string-keyed tables. Other key types are refused at dump time with
`logged_policy.policy.json_context_key`; JSON could otherwise change `1` to
`"1"` and alter the policy. Use `model_dump(mode="python")` or trusted pickle
for typed keys. Built-in `TARGET_POLICY_V1` uses integer keys and is Python-only.

```python
from increment.estimators import TabularPolicy

policy = TabularPolicy(
    policy_id="p",
    version="v1",
    probabilities={"web": {"A": 0.5, "B": 0.5}},
    default={"A": 1.0},
)
assert TabularPolicy.model_validate_json(policy.model_dump_json()) == policy

typed = TabularPolicy(
    policy_id="p", version="v2", probabilities={1: {"A": 1.0}}, default={"A": 1.0}
)
assert TabularPolicy.model_validate(typed.model_dump(mode="python")) == typed
try:
    typed.model_dump_json()
except Exception as exc:
    assert exc.code == "logged_policy.policy.json_context_key"
```

See [Persisting a `TabularPolicy`](guides/logged-policy.md#persisting-a-tabularpolicy).




## Analysis and reporting

`increment.workflows.unit_counts(experiment, reader)` returns enrolled counts
by canonical group label, including excluded units as `"(unassigned)"`. The
source must retain total-grain counts; day-axis views refuse.

`increment.artifacts.artifact_context(experiment, reader)` returns the trusted
context for a definitions-backed experiment. Pass it as `expected_context` when
opening an artifact published from that experiment.

`increment.workflows.allocation_history(experiment, reader, population=...)`
returns a PyArrow table with `experiment_id`, `analysis_population`, `ds`,
`group_id`, `n_daily`, and `n_cumulative`, ordered by population, date, and
arm. Native assigned cohorts are binned by first exposure date; triggered
cohorts start at their first eligible trigger. Artifact-backed assigned history
is available only when the artifact retains assignment identity rows, and
remains aggregate rather than per-unit replay data; otherwise it refuses with
`evidence.assignment.identity_unavailable`. Triggered artifact history is not
available. Clustered sources refuse with `CapabilityError`.

### Mixed-covariate fixed-horizon CUPED

On per-unit fixed-horizon inputs such as `from_frame(..., shape="summary")`,
declare inputs on `Method.cuped_multicovariate(covariates=...)`, using
`CupedCovariate` or the binding-aware `CupedCovariateBinding` for each input.
Each declaration has a `name`, `kind="continuous"` or `"categorical"`, and a
`missing` policy (`"refuse"` or `"impute-indicator"`). Categorical values
must be strings. Multicovariate CUPED supports mean, conversion, and ratio
metrics; ratio metrics use the same declared covariates for numerator and
denominator. The scalar `Method.cuped(covariates=...)` factory is for one
continuous covariate. Both factories accept a column name in place of a
declaration: `"pre"` means `CupedCovariate(name="pre", kind="continuous")`, so
categorical covariates are always declared explicitly. See the runnable
[mixed-covariate CUPED recipe](guides/cuped.md#a-mixed-covariate-dataframe-recipe).

Multicovariate CUPED uses HC2 uncertainty and a Bell–McCaffrey Student-t
approximation, unlike scalar `cuped`, which retains its separate
Welch–Satterthwaite method. It is fixed-horizon only. Native definitions and
verified unit-day artifacts fit continuous/mixed models in the warehouse
without transferring unit rows; only the small triangular solve and
finalization run client-side. A fitted continuous/mixed fit can be exported in
a format-13 fitted envelope and replayed from `from_moments`, including
reintervalization at a changed alpha. A moments cube cannot refit a model or
reconstruct a missing fitted envelope. Clustered assignment and sequential
inference are unsupported. Fits outside M1 are returned as unavailable with
`estimation.cuped_linear.support_region`, not silently replaced by an
unadjusted result. Ratio fits also enforce the M1 raw denominator-precision
bound. See [M1 and statistical limits](guides/cuped.md#mixed-numeric-and-categorical-covariates).

The preregistered coverage campaign in `calibration/cuped_linear.py` has not
been run; its coverage is not established. External-prediction training
(tracker #72) and longitudinal dependence (tracker #80) are not implemented.
See [campaign status and commands](validation.md#mixed-covariate-linear-cuped).

The day-axis collections returned by daily and as-of views, values or lift, are
ordered chronologically by day, then by requested metric and a stable row
identity order. The order is independent of backend row order.

`increment.workflows.available_metrics(experiment, reader)` lists undeclared
saved per-unit metrics on the experiment's unit, in definitions order. It
excludes report-only `total` and `active` metrics and metrics for other
entities. Whole-window run, breakout, as-of lift, as-of values and daily
values views accept selected names through `run(..., exploratory_metrics=...)`.
Lift rows from the first three carry `role="exploratory"`, join no plan family,
and use two-sided full-plan `alpha`; as-of and daily absolute values have no
role. Declared rows are unchanged. Use `metrics=[]` to read only exploratory
metrics. Unknown or declared names refuse before querying with
`facade.analysis_config.exploratory_metric_unavailable`. Other sources refuse
with `facade.analysis.exploratory_metrics_source_limited`; registered
sequential plans refuse with `facade.analysis.exploratory_metrics_sequential`.
`prepare_dashboard` reads every offered added metric in the same pinned snapshot as the headline.

::: increment.Metric

::: increment.Method

`MethodSpec` is the serializable method declaration, including CUPED inputs.

::: increment.MethodSpec

::: increment.estimators.MixturePrior

::: increment.estimators.StudentTPrior

::: increment.estimators.RelativeLiftPrior

::: increment.estimators.moments_from_summaries

::: increment.estimators.Normal

## Dataframe entry points

::: increment.MetricSpec


::: increment.estimators.to_frame

::: increment.estimators.impute

## Designs

::: increment.Design

::: increment.Randomized

::: increment.Observational

::: increment.Encouragement

::: increment.UptakeSpec

::: increment.ExclusionRestriction

::: increment.AdjustmentSet

## Assignment and study contracts

::: increment.estimators.Assignment

::: increment.estimators.ParallelAssignment

::: increment.estimators.IndependentBernoulliOrder

::: increment.estimators.SharedScheduleOrder

::: increment.estimators.SwitchbackWindow

::: increment.estimators.SwitchbackAssignment

::: increment.estimators.ParallelStudyEnvelope

::: increment.estimators.SwitchbackStudyEnvelope

::: increment.estimators.StudyEnvelope

The artifact API controls how immutable unit-day data is published and adopted.
The store authorizes namespaces; callers provide trusted context and pinned
generation references. Artifact contract modules provide the context, catalog,
and digest helpers.


| Model | Purpose |
| --- | --- |
| `UnitDayArtifactRef` | Pins an immutable artifact generation. |
| `ArtifactRelationRef` | Binds a relation and its digests to that generation. |
| `MeasureManifest` | Records measure provenance and freshness. |
| `ArtifactContext` | Binds canonical context JSON (format 2, hash-only source recipes, no source SQL) to its SHA-256 digest (encoding integrity, not authenticity). Format 1 is retired; republish. |
| `UnitDayArtifactManifest` | Captures the complete artifact manifest. |
| `ExtensionRefBase` | Carries relation, definition, and source digests. |
| `BreakoutDimensionExtension` | Describes a pre-exposure breakout dimension. |
| `FactorDimensionExtension` | Describes a pre-exposure factor dimension. |
| `ClusterIdentityExtension` | Identifies the clustering relation. |
| `CupedPreperiodExtension` | Supplies a pre-period measure. |
| `AssignmentCountsExtension` | Captures assignment population counts. |
| `TriggerPopulationExtension` | Version-3, cutoff-bound trigger membership with trigger-feed completeness evidence. |
| `TriggerMeasureStatsExtension` | Singleton metric trigger-relative per-unit/day sufficient statistics bound to trigger membership. |
| `EncouragementUptakeExtension` | Captures encouragement uptake data. |
| `SiteVolumeExtension` | Records site-level measure volume and freshness. |
| `UnitCovariateExtension` | Carries one declared numeric per-unit covariate. |
| `UnitCovariateLevelExtension` | Carries one declared categorical per-unit covariate, including nulls. |
| `ArtifactExtensionRef` | Tagged union of the eleven concrete extension references. |
| `ArtifactExtensionRequest` | Tagged union of the eleven concrete extension requests. |

These models and tagged unions are importable from `increment.artifacts`.
They describe the published format without exposing source-loading machinery.

::: increment.artifacts.RelationLocator

::: increment.artifacts.RelationRole

::: increment.artifacts.BaseRelations

::: increment.artifacts.Freshness

::: increment.artifacts.SimpleMetricMeasure

::: increment.artifacts.RatioMetricMeasure

::: increment.artifacts.MetricMeasure

### Artifact extensions

These references describe artifact dimensions, assignment, trigger membership
and outcomes, uptake, and site-volume extensions.

### Artifact requests

Requests validate extension definitions before publication.

::: increment.artifacts.ExtensionRequestBase

::: increment.artifacts.BreakoutDimensionRequest

::: increment.artifacts.FactorDimensionRequest

::: increment.artifacts.ClusterIdentityRequest

::: increment.artifacts.CupedPreperiodRequest

::: increment.artifacts.AssignmentCountsRequest

::: increment.artifacts.TriggerPopulationRequest
::: increment.artifacts.TriggerMeasureStatsRequest

::: increment.artifacts.EncouragementUptakeRequest

::: increment.artifacts.SiteVolumeRequest

::: increment.artifacts.UnitCovariateRequest

::: increment.artifacts.UnitCovariateLevelRequest

### Artifact publication and storage

`from_definitions(..., source_snapshot_evidence=...)` accepts
`increment.artifacts.SourceSnapshotEvidence` only when the source provides a timezone-aware
event-time cutoff and, optionally, certified per-feed completeness times.
Without a cutoff, Increment does not invent one: assigned-only operations remain
available, but triggered membership, triggered outcomes, and trigger-evidence
publication refuse with `source.native.trigger_evidence_required`. Missing feed
certification stays unknown; maximum observed timestamps, publication time, and
experiment end do not prove completeness. Triggered artifact outcome requests
select one `trigger_measure_stats` item per `(trigger, metric)`, bound to the
version-3 membership digest and the same pinned cutoff.

::: increment.artifacts.SourceSnapshotEvidence


Publication connects validated context to immutable snapshots in the
authorized artifact store.

::: increment.artifacts.ArtifactPublication

::: increment.artifacts.ArtifactSnapshot

::: increment.artifacts.ArtifactStore

::: increment.artifacts.WarehouseArtifactStore

::: increment.artifacts.artifact_context

::: increment.artifacts.publish_unit_day_artifact

::: increment.artifacts.ArtifactExtensionCatalogEntry

::: increment.artifacts.unit_day_artifact_extension_catalog

### Digests and hashing

Canonical encodings and SHA-256 helpers keep artifact identities deterministic
across publication and requests.

::: increment.digest.ArtifactDigestError

::: increment.digest.DigestType

::: increment.digest.FieldSpec

::: increment.digest.RelationDigests

::: increment.digest.canonical_schema_bytes

::: increment.digest.canonical_row_bytes

::: increment.digest.canonical_rows_bytes

::: increment.digest.canonical_json_bytes

::: increment.digest.schema_sha256

::: increment.digest.content_sha256

::: increment.digest.digest_relation

::: increment.digest.manifest_sha256

::: increment.digest.context_sha256

::: increment.digest.request_sha256

::: increment.digest.extension_definition_sha256

::: increment.digest.extension_source_provenance_sha256

## Logged-policy evaluation

Off-policy contrast compares two registered policies using a decision trace
logged under one fixed policy version. It uses `LoggedTrace.from_records` or
`from_frame`, not an experiment builder. See the
[guide](guides/logged-policy.md) for the estimand, assumptions, and floors.
Each constructor requires exactly one logging-law route: `registry=`, complete
record-level `logging_distributions=`, or frame
`logging_distribution_column=`. The estimator and admission bounds are the
same for either route.


::: increment.estimators.estimate_policy_contrast

::: increment.estimators.LoggedTrace

::: increment.estimators.PolicyRegistry

::: increment.estimators.TabularPolicy

::: increment.results.PolicyValueContrast

## Switchback results

::: increment.results.ContrastResult

::: increment.results.ContrastResults

## Declared analysis policy

::: increment.AnalysisPlan

::: increment.MultiplicitySpec

::: increment.ExperimentMetric

::: increment.InferenceSpec

::: increment.Winsorization

## Sequential inference

Continuous means use `InferenceSpec(kind="asymptotic_mean")` with an
ordinary fixed-allocation design. The source binds registration before capture;
`expected_decision_sample_size` optionally sets pre-outcome tuning.
For conversion and retention, `InferenceSpec(kind="always_valid",
baseline_rate=...)` binds an exact Bernoulli e-process from the plan alone.
Ratios may be convertible to means, but that conversion does not itself provide
the same sequential guarantee. See
[sequential conversion monitoring](guides/sequential-inference.md#sequential-monitoring-of-a-conversion-metric)
and the [route decision table](guides/sequential-inference.md#choose-the-route-by-the-metric-and-the-guarantee-you-need).
Definitions-based experiments specify arm weights in `Experiment.allocation`.
See [ordinary continuous monitoring](guides/sequential-inference.md#ordinary-continuous-monitoring)
for assumptions, finalization, and the qualified asymptotic guarantee.


::: increment.estimators.AlwaysValid

::: increment.estimators.AsymptoticMean

::: increment.estimators.ScalarMeanModel

::: increment.estimators.AsymptoticSequentialEvidence

::: increment.estimators.AsymptoticSequentialResult

::: increment.estimators.SequentialRegistration

::: increment.estimators.PredeclaredAdjustment

::: increment.estimators.fit_predeclared_adjustment

::: increment.estimators.SequentialModel

::: increment.estimators.SequentialCell

::: increment.estimators.SequentialCompliancePolicy

::: increment.estimators.SequentialSnapshot

::: increment.estimators.snapshot_from_json

For a dataframe registration, `synthesise_metric` derives a metric from its
`MetricSpec`, and `frame_observation_mapping` records the physical column roles
passed to `sequential_definition_id`. Declare this binding before reading outcomes.

::: increment.estimators.synthesise_metric

::: increment.estimators.frame_observation_mapping

::: increment.estimators.capture_sequential_snapshot

::: increment.estimators.declare_sequential_freeze

::: increment.estimators.estimate_sequential

::: increment.estimators.sequential_definition_id

::: increment.estimators.PredictivePrior

::: increment.estimators.JointReveal

## Power planning

Plan fixed-horizon sample size, power, or minimum detectable effect (MDE) with
the runtime's deployed decision method. Binomial and switchback planning have
different approximations and limits.

!!! warning "Judge enumerated binomial targets by their lower bound"
    For enumerated binomial results, a sample size or effect reaches a target
    only when `power_lower` reaches it, even when `power` reports an enumerated
    point. Closed-form and asymptotic planning routes have no enclosure
    (`power_lower` and `power_upper` are `None`); assess their targets using the
    reported model `power`.

??? info "Statistical details"
    Fixed-horizon binomial planning estimates rejection probability over possible
    event counts. Enumerated results include an enclosure (`power_lower`,
    `power_upper`) conditional on the deployed SciPy/Boost special-function
    error model—not a cross-build floating-point proof. `power` is the
    enumerated point when its maximum absolute distance to either endpoint is
    at most `1e-6` (`power_basis="exact"`); otherwise it is the enclosure's
    lower end (`power_basis="lower_bound"`). A size or effect reaches its target
    only when that lower end does. The dense closed-form route gives a
    model-based point estimate without an enclosure.

    `PowerResult.numerical_qualification` records this scope:
    `scipy_special_function_error_model_conditional_v1` for enumerated results
    and `closed_form_model_only_v1` for the asymptotic model. Requesting an
    unresolved point or reaching the sample-size ceiling with an enclosure
    covering the target refuses with `power.binomial_probability_unresolved`;
    the latter includes `n_per_arm`. There is no accuracy-tuning option.

    Binomial MDE search finds the earliest detectable region to `1e-8` absolute
    and `1e-8` relative tolerance on the relative-effect scale, not the first
    representable float. It reports power at the returned effect. A resolved
    supplied-effect result may return `mde_relative=None` and
    `mde_unavailable_reason="numerical_resolution"`; an unresolved standalone
    MDE refuses with `power.minimum_detectable_effect.numerical_resolution`.
    The planning identity is `hybrid_finite_plus_delta_v3`; recompute persisted
    v1 and v2 plans. See the [planning guide](guides/power-analysis.md#conversion-and-retention-planning-follows-the-runtimes-route)
    for route assumptions and a statsmodels comparison.

    Switchback users can fit a baseline with `source.planning_baseline(metric)`
    and pass it to the three `switchback_*` solvers. No manually supplied
    reference effect, covariance, or population certificate is needed. The
    result remains a model-conditioned moment-t approximation; see
    [switchback planning](guides/power-analysis.md#switchback-contrasts).

    Complete-law simulation declarations and oracle solvers are in
    `increment.semantics.unit_cycle` and `increment.power.unit_cycle`, outside
    the package-root and ordinary power-planning exports.

::: increment.power.ArmPlanningProcedure

::: increment.power.AnalysisAxes

::: increment.power.FamilyPolicy

::: increment.power.MetricCapabilities

::: increment.power.PlanningFamilyExpansion

::: increment.power.RelativeDecisionPolicy

::: increment.estimators.FixedInference

::: increment.estimators.SummaryStats

::: increment.estimators.Baseline

::: increment.estimators.SwitchbackBaseline

::: increment.estimators.ProspectiveAssumptionProvenance

::: increment.estimators.UnitCycleReference

::: increment.estimators.UnitCycleTApproximation

::: increment.estimators.UnitCycleVarianceEnvelope

::: increment.estimators.PowerDesign

::: increment.estimators.required_sample_size

::: increment.estimators.achieved_power

::: increment.estimators.minimum_detectable_effect

::: increment.estimators.power_curve

::: increment.estimators.switchback_required_blocks_or_units

::: increment.estimators.switchback_achieved_power

::: increment.estimators.switchback_minimum_detectable_effect

::: increment.estimators.unit_cycle_power_lower_bound

## Diagnostics and robustness

::: increment.estimators.sample_ratio_mismatch

::: increment.estimators.allocation_posterior_bands

::: increment.estimators.absorb_factor

`increment.estimators.confounding_sensitivity` reports a marginal conversion risk-ratio interval for an observational `LiftEstimate`; `increment.results.ConfoundingSensitivity` is its receive-only result type.

`increment.workflows.health_check(experiment, reader)` combines assignment
balance, triggered-cohort balance, descriptive trigger rates, retained
source-maturity/completeness evidence, and declared trigger assumptions. Use it
alongside estimates; it is not a general safety verdict or causal-validity test.
Missing source evidence remains unavailable with its identity and reason. A
non-rejected SRM does not prove valid assignment.

For triggered experiments, inspect assigned and triggered checks separately.
Balanced rates do not remove the assumptions of treatment-independent
triggering, no pre-trigger treatment effect, and stable trigger order.
Sequential triggered analyses also assume `triggered_look_predictability`:
looks, stops, and freezes use only already-revealed triggered-chain data.
Assigned results must not reveal future triggered outcomes, including for the
same metric. The health check does not verify an analyst's decision rule.

::: increment.estimators.confounding_sensitivity

::: increment.results.ConfoundingSensitivity

For fixed-horizon IPTW/AIPW conversion risk ratios, confounding sensitivity
transforms an existing `LiftEstimate`. Binary outcome status is caller-attested,
not verified; robustness is not identification.

```python
import pandas as pd

import increment
from increment.workflows import health_check

units = pd.DataFrame(
    {
        "unit": ["c1", "c2", "t1", "t2"],
        "arm": ["control", "control", "treatment", "treatment"],
        "value": [1.0, 0.0, 1.5, 1.0],
    }
)
experiment, reader = increment.from_frame(
    units,
    shape="summary",
    unit="unit",
    group="arm",
    control="control",
    metrics={"value": "mean"},
)
report = health_check(experiment, reader)
for check in report.checks:
    print(check.check, check.analysis_population, check.availability, check.conclusion)
```

::: increment.workflows.health_check

## Conditional effects and targeting

`estimate_cate` estimates how treatment effects vary with user characteristics.
Validation and targeting refit through honest or nested splits; their reports
give evidence for those procedures, not for a separate `estimate_cate` fit.
Each operation takes the `(experiment, reader)` pair from a builder, reads
the experiment's unit-grain rows (triggered units when a trigger is declared),
and records the source identity on its report.

!!! warning "Prediction is not permission to deploy"
    `TargetingRule.predict` scores a candidate; `recommendation` remains the
    deployment evidence gate. Supply the full member roster for each cluster
    when predicting with a cluster rule.

??? info "Statistical and deployment details"
    `estimate_cate(..., cluster_weight="member_count")` gives every member equal
    weight. Set `cluster_weight="equal"` to give each observed cluster equal
    total weight; this requires a cluster column. Intervention grain does not
    change the default. Centering, regression, covariance, and ARD use the
    selected weights.

    Clustered fits use a grouped-score sandwich scaled by `K/(K-1)`, counting
    all observed cluster IDs, including singleton and constant-residual
    clusters. They use no row HC2 divisors or extra row-count corrections.
    Scalar intervals use `t(K-1)`; the interaction Wald quadratic divided by
    dimension `q` uses `F(q, K-1)`. Without clusters, HC2 and ARD are unchanged.

    `CateResult.dimension`, `n_clusters`, `reference_df`, and immutable `vcov`
    hold fit-level inference metadata reused by CATE and contrast projections.
    `se_unadjusted` fits `[1, d]` separately with the same cluster weights and
    sandwich, stored as immutable `unadjusted_vcov`. Covariances stay in the
    live result, not report-only dumps; reports include counts, dimension,
    reference degrees of freedom, and selected weighting.

    Clustered fits raise `InvalidRequestError` with `estimation.cate.*` codes:
    `insufficient_clusters` (fewer than two clusters), `rank_deficient`,
    `invalid_covariance`, `single_cluster_direction`, `singular_wald`, and
    `uncertainty_unavailable`. Singular full covariance alone does not block a
    supported scalar query. An unavailable required interaction Wald test does
    refuse the fit.

    Validation and policy APIs keep `cluster_weight` and cluster IDs through
    the honest split and nested selection. Validation reports member counts
    separately from independent held-out clusters. JSON preserves numeric
    nulls and `unavailable_reason`; unavailable AUTOC evidence keeps the gate
    closed. A clustered constant score reports
    `estimation.targeting.degenerate_rank_distribution`, rather than
    manufacturing evidence from repeated members. Its rank evidence is
    unavailable, not an exception. Training or holdout masks that split
    clusters refuse with `estimation.crossfit.cluster_split`.

    `targeting_rule` and `select_targeting_rule` accept
    `deploy_grain: Literal["unit", "cluster"] | None = None`. Only a declared
    `intervention_grain="cluster"` defaults to cluster deployment. Dependence
    clusters alone keep unit policies, including mixed-treatment observational
    clusters. A unit policy for a cluster intervention refuses before reading
    data with `estimation.targeting.unsupported_unit_deployment`.

    Cluster deployment averages member scores, orders clusters by descending
    score and canonical ID, then takes the longest prefix that fits the budget.
    `cluster_weight="member_count"` budgets members; `"equal"` budgets clusters.
    The same weights apply to fitting, selection, and policy evaluation. A
    cluster is never split or skipped to fill unused capacity. Fractions `0`
    and `1` select nobody and everybody; an oversized first cluster selects
    nobody. `fraction` is requested share; `achieved_fraction` is realized
    share, also retained by inner `FractionScore` rows.

    `CateResult.score(cols, *, cluster_ids=None, deploy_grain=None)` returns an
    aligned unit array or an immutable tuple of `ClusterScore(cluster_id, score,
    member_count)` records in canonical cluster-ID order. IDs are separate
    metadata. `TargetingRule.predict` returns aligned Boolean actions from its
    saved `CateScoreState`: unit rules use a frozen cutoff; cluster rules pool
    the supplied batch, apply the budget, and broadcast each cluster's action.
    Supply the full member roster for each cluster. `predict` scores a
    candidate; `recommendation` remains the deployment evidence gate. Empty
    candidates have no conditional policy effect and return
    `estimation.targeting.empty_group`. A cluster rule's `threshold` is
    descriptive; its ID tie-break and prefix budget determine selection.

    Policy JSON includes the fitted basis, knots, category levels, centering and
    coefficients, so `TargetingRule.model_validate_json(rule.model_dump_json())`
    predicts without fitting again.
    CATE report dumps are report-only; serialize `score_state` for portable
    point prediction.

::: increment.estimators.Covariate

::: increment.estimators.ClusterBootstrap

::: increment.estimators.estimate_cate

::: increment.estimators.validate_cate

::: increment.estimators.select_targeting_rule

::: increment.estimators.targeting_rule

## Segment analysis and rollout

::: increment.estimators.segment_heterogeneity

::: increment.estimators.segment_contrast


Rollout recommendations give each usable segment equal weight. Exposure-
weighted recommendations are not supported.

??? info "Why rollout recommendations are unweighted"
    An exposure-weighted policy value was evaluated and left out. Under
    weighting, the winner's-curse correction did not meet the accuracy bar of
    the adopted unweighted correction. A weighted headline without an honest
    correction for selection bias would be misleading.

::: increment.estimators.segment_rollout_recommendation

## Exploratory multiplicity

Use `select_exploratory_family` to correct eligible whole-window and segment
results together. It accepts only uncorrected fixed-horizon decision rows.

??? info "Family membership and interval details"
    `select_exploratory_family` corrects whole-window `LiftEstimate` rows and
    segment `BreakoutEstimate` rows as one Benjamini-Hochberg family at FDR
    level `q`. Each returned row records `discovery`, `family_axes`, `family_q`,
    `family_threshold`, and `family_size`. A selected row's interval is
    reissued at Benjamini-Yekutieli level `1 - R*q/m`, capped at its nominal
    level, and matches the breakout view's row for the same cell under
    `AnalysisPlan(view_multiplicity=MultiplicitySpec(correction="bh", q=q))`.
    Unselected rows keep nominal intervals.

    Rows retain canonical `family_procedure` (`"bh"`, `"e_bh"`, or
    `"bonferroni"`). Older serialized rows without this field remain `None`;
    presentation reports it as unrecorded rather than inferring it.

    Every refusal names offending rows in its `rows` context:

    | Combination | Classification |
    |---|---|
    | Mean, ratio, and CUPED rows (Wald log interval) | Supported: reissued from persisted statistics and reference. |
    | Conversion and retention (exact binomial) | Supported: reinverted from persisted counts; one-sided geometry is kept. |
    | Clustered ratio (Fieller set) | Supported: reinverted from persisted joint reference. |
    | No relative interval (non-positive arm mean), selected by an absolute margin or additive evidence against zero | Supported: additive interval uses persisted `abs_diff`, `abs_se`, reference, and `abs_alpha`, never narrower than nominal. Rows serialized before `abs_alpha` are refused with `estimation.family.exploratory_construction`. |
    | Breakout segments and whole-window rows | Supported: one family across metric, arm, and segment. |
    | Design-excluded cells (a missing arm, or fewer than two units in an arm under a method that estimates its variance; exact-binomial conversion and retention rows stay eligible at one unit) | Not hypotheses; returned unchanged outside the family. Outcome-based exclusions, including a control arm lost to a non-positive mean, remain in `m` as non-rejections and are never selected. |
    | Informative prior | Posterior fields may change; selection uses persisted sampling evidence. Prior-bound rows without a proven sampling-availability marker refuse with `readout.legacy.sampling_unreconstructible`. |
    | Sequential inference | Unfinished; refused with `estimation.family.exploratory_sequential`. |
    | Quantile, percentile-winsorized, and additive-scale rows | Unfinished; refused with `estimation.family.exploratory_construction` because intervals cannot be reissued without approximation. |
    | Already-corrected, sensitivity, or day-axis rows | Refused with `estimation.family.exploratory_pre_corrected`, `estimation.family.exploratory_non_decision`, or `estimation.family.exploratory_row`. |

::: increment.estimators.select_exploratory_family

`exploratory_family_exclusion` applies the same admissibility test to one row and
returns the reason it cannot join the family, or `None`. Exclude ineligible rows
and report the returned reason instead of refusing the whole family; refusal
context uses the same values in `reasons` or `constructions`.
One-sided (`greater`/`less`) Wald, exact binomial and Fieller rows are reissued
exactly, with their one-sided geometry, and are not excluded.

::: increment.estimators.exploratory_family_exclusion

## Errors

::: increment.IdentificationGate

::: increment.estimators.IdentificationError

::: increment.estimators.CapabilityError

### Errors and refusals

Typed errors and refusal specifications describe invalid definitions,
unsupported requests, and wire-format failures.

An arm-lift readout with no observed treatment arm raises
`InvalidRequestError` with code `readout.arms.no_treatment`. Its context
identifies `control_group` and `observed_arms`; supply at least one
non-control arm to estimate a contrast. This does not prevent reading
arm-level counts or running an otherwise defined allocation diagnostic.

Heterogeneity estimation checks its identification contract before reading
outcomes. `InvalidRequestError` codes and their `context`:

- `cate.identification.randomized_only` (`caller`, `mechanism`):
  `estimate_cate` needs a randomized source.
- `cate.identification.unsupported_mechanism` (`caller`, `mechanism`,
  `supported`): the design is neither randomized nor observational.
- `cate.identification.unsupported_missing_policy` (`caller`, `missing`): an
  observational design must declare `missing="refuse"` for this path.
- `cate.identification.unsupported_max_smd` (`caller`, `max_smd`): the
  observational `max_smd` balance gate is not implemented for this path.

::: increment.estimators.CodedError

`CodedModel` and `unwrap_coded` are public from `increment.errors`, not the
root `increment` namespace.

`CodedModel` and every public input model that inherits it surface known
field-validation failures from direct construction and direct `model_validate`,
`model_validate_json`, and `model_validate_strings` calls as
`InvalidRequestError` refusals with stable `model.field.*` codes and structured
context. Definition-specific validators raise `DefinitionError`; shared
finite-sample metric-type and CUPED refusals raise `InvalidRequestError` with
the same `conversion_inference.finite_sample.*` code and structured context as
frame, estimation and planning requests. Catch `CodedError` when handling both
kinds by code. Pydantic schema boundaries such
as `TypeAdapter` and an ordinary `BaseModel` containing one of these models
still raise `ValidationError`: Pydantic captures the refusal because
`CodedError` intentionally remains compatible with `ValueError`.
Recover the coded refusal explicitly at those boundaries:

Only `CodedModel` (including `Definitions`) also translates declared-field
`Field` constraint failures: they raise
`InvalidRequestError` (a `ValueError`), with a `model.field.*` code, rather
than `pydantic.ValidationError`. Code that catches validation failures from
these models must catch `(pydantic.ValidationError,
increment.errors.InvalidRequestError)` (or `ValueError`) rather than
replacing one with the other. Uncoded-validator, root-level, and nested
non-coded-model failures are reported as `definition.validation` with field
locations when loading YAML definitions.

```python
from pydantic import TypeAdapter, ValidationError

from increment.estimators import DefinitionError
import increment
from increment.errors import unwrap_coded

try:
    TypeAdapter(increment.Definitions).validate_python({"day_boundary": "EST"})
except ValidationError as exc:
    try:
        unwrap_coded(exc)
    except DefinitionError as coded:
        refusal = {"code": coded.code, "context": dict(coded.context)}
    else:
        raise
```

::: increment.errors.CodedModel

::: increment.estimators.DefinitionError

::: increment.estimators.InvalidRequestError

::: increment.estimators.RefusalSpec

::: increment.errors.RETIRED_CODES

::: increment.estimators.UnsupportedRequestError

::: increment.estimators.WireFormatError

::: increment.errors.unwrap_coded

### Warnings

Library advisories are instances of `IncrementWarning` (or
`IncrementRuntimeWarning`/`IncrementDeprecationWarning`, which also satisfy
`filterwarnings`/`pytest.warns` matched against `RuntimeWarning`/
`DeprecationWarning`), carrying a stable `.code` and immutable `.context`
alongside the free-text message -- the warning counterpart to `CodedError`.
Warnings with a declared deduplication scope also carry an immutable
`.dedupe_key`. Randomized lift-cell readouts suppress repeated emissions with
the same key while replaying captured estimator warnings within one operation;
warnings without a key are not suppressed by that replay path.

Data-quality warnings from dataframe sources respect the current Python warning
filter on every run, even when intermediate calculations are cached. Each cached
calculation emits its warnings at most once per run, whether the run reads live
data or takes a snapshot.

Filter and assert on `.code` rather than message text:

```python
import warnings

from increment.estimators import IncrementWarning

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    ...  # a call that may emit a library advisory
codes = {w.message.code for w in caught if isinstance(w.message, IncrementWarning)}
```

::: increment.errors.IncrementWarning

::: increment.errors.IncrementRuntimeWarning

::: increment.errors.IncrementDeprecationWarning

::: increment.errors.UnverifiedWarehouseWarning

## Portfolio decisions

Use [the portfolio decision guide](guides/portfolio-decisions.md) to build an
as-of report from registration, decision and deployment records. This path
does not rerun an experiment or decide whether to launch.

::: increment.portfolio.summarize_decisions

::: increment.portfolio.DecisionSummary

::: increment.portfolio.compare_ship_rules

::: increment.portfolio.ReplayReport

::: increment.portfolio.observed_frontier

::: increment.portfolio.capture_joint

::: increment.portfolio.JointProtocol

::: increment.portfolio.JointCapture

::: increment.portfolio.frontier

::: increment.portfolio.FrontierObjective

::: increment.portfolio.FrontierGuardrail

::: increment.portfolio.FrontierReport

### Experiment archive

See [results in a store](guides/replication-synthesis.md#results-in-a-store) and
[a program's track record](guides/track-record.md).

::: increment.portfolio.ExperimentArchive

::: increment.portfolio.ArchivedMetric

::: increment.portfolio.TrackRecord

::: increment.portfolio.ShippedImpact

### Cross-experiment evidence

See [comparing effects across experiments](guides/portfolio-tradeoffs.md#compare-effects-across-experiments).

::: increment.portfolio.TrialRegistration

::: increment.portfolio.TrialEffect

::: increment.portfolio.TrialEvidence

::: increment.portfolio.EvidenceCorpus

::: increment.portfolio.estimate_trial_relationship

::: increment.portfolio.TrialRelationship

## Program impact

Use [the program impact guide](guides/program-impact.md) to compare two
randomized groups at one outcome horizon. The result is an effect per
originally assigned unit, not a return on investment.

::: increment.portfolio.measure_impact

::: increment.portfolio.ImpactProtocol

::: increment.portfolio.ImpactReport
## Replication synthesis (`increment.synthesis`)

Use [the replication guide](guides/replication-synthesis.md) to combine
independent final comparisons. This is a consumer of results, not another
way to load data.

::: increment.synthesis.Member

::: increment.synthesis.ReplicationSet

::: increment.synthesis.Replication

::: increment.synthesis.SummaryRows

::: increment.synthesis.capture

::: increment.synthesis.synthesize

::: increment.synthesis.SynthesisResult

## Historical treatment-effect priors (`increment.historical_prior`)

Learn a prior from comparable completed experiments and apply it to a new
estimate. This works on estimates and standard errors, not warehouse data
or an experiment's decision rules.

::: increment.historical_prior.ExperimentEffect

::: increment.historical_prior.fit_treatment_effect_prior

::: increment.historical_prior.HistoricalPrior

::: increment.historical_prior.EffectSummary

### Optional validation on later experiments

Use archived native results to check a frozen Normal prior against a
benchmark. This workflow is separate from `fit_treatment_effect_prior`.
See [when to use it and which experiments qualify](guides/priors-and-decisions.md#check-a-frozen-prior-on-later-experiments).

::: increment.historical_prior.Baseline

::: increment.historical_prior.Cohort

::: increment.historical_prior.History

::: increment.historical_prior.PinnedRun

::: increment.historical_prior.SamplingBasis

::: increment.historical_prior.PriorHeader

::: increment.historical_prior.fit_prior

::: increment.historical_prior.FrozenPrior

::: increment.historical_prior.evaluate_prior

::: increment.historical_prior.PriorEvaluation

::: increment.historical_prior.HoldoutStatistics

::: increment.historical_prior.PriorPrediction

::: increment.historical_prior.WinCounts

::: increment.historical_prior.update_prior

::: increment.historical_prior.PriorUpdate

## Results (`increment.results`)

Sitewide behavior is exposed through
`increment.estimators.sitewide(experiment, reader, metric=...)`, with output
values available from the receive-only results namespace.

`sitewide(experiment, reader, metric, population="assigned")` reports an assigned
intent-to-treat whole-site impact, including when the experiment declares a
trigger. For triggered experiments, `population="triggered"` reports a
conditional impact scaled to enrolled units in finalized trigger membership.
Both populations require an unwindowed metric whose components use sum or
count aggregation. Conversion metrics refuse with
`facade.analysis.sitewide_metric_unaligned` before evidence is loaded because
the converter indicator is not additive across events; declare a count metric
on the conversion fact to read conversion events site-wide. Windowed and other
non-additive aggregations use the same refusal.
Triggered sitewide additionally requires a declared experiment end. It uses
calendar-window outcomes (not `run()`'s trigger-anchored windows) and
discloses membership assumptions, allocation-balance evidence, provenance,
and its exploratory unadjusted multiplicity status on the result.
`SitewideImpact` and `SitewideRatioImpact`
include `analysis_population`, `window`, `membership_cutoff`, `snapshot_id`,
`scaled_units`, `unobserved_members`, `assumptions`, `allocation_balance`, and
`allocation_balance_unavailable_reason` (the integrity code when a triggered
balance cannot run because allocation is undeclared).
The paired-provenance check is content-bound only for artifacts; native
`snapshot_id` reflects declared `SourceSnapshotEvidence`, not table contents.

`increment.results.LiftEstimate.family_procedure` identifies the canonical correction
procedure retained with the result's family (`e_bh`, `bonferroni`, or `bh`), when
applicable. Its read-only `reason` exposes only the persisted reason for a coded cell
failure (the context reason, or the failure code); it does not combine other unavailable
sampling or interval reasons.

::: increment.results.Estimate

::: increment.results.LiftEstimate

::: increment.results.BinomialConfidenceSet

::: increment.results.WinsorConfidenceSet

::: increment.results.WinsorInferenceSpec

::: increment.results.BootstrapReference

::: increment.results.InfluenceReference

::: increment.results.RankReference

::: increment.results.WinsorPermutationTest

::: increment.results.IndependentMeanComponent

::: increment.results.IndependentMeanReference

::: increment.results.SetEndpoint

::: increment.results.SetInterval

::: increment.results.SwitchbackAssignmentDiagnostic

::: increment.results.SwitchbackPowerResult

::: increment.results.UnitCycleFailureCount

::: increment.results.UnitCycleLawMoments

::: increment.results.UnitCyclePowerLowerBoundResult

::: increment.results.UnitCycleModelPowerResult

::: increment.results.UnitCycleModelMdeResult

::: increment.results.UnitCycleModelRequiredUnitsResult

::: increment.results.AllocationBalance

::: increment.results.PolicyValueContrast

::: increment.results.AnalysisEnvelope

::: increment.results.ResultCell

::: increment.results.ReadoutResults

Binomial rows persist `binomial_set.numerical_qualification`:
`scipy_special_function_error_model_conditional_v1` states the finite-sample
arithmetic qualification conditional on the deployed SciPy/Boost special-function
error model, not a cross-build proof. Supported rows saved before this field was
introduced load as `legacy_unrecorded_v1`, which makes no arithmetic qualification
claim.

::: increment.results.JointContrastReference

::: increment.results.RelativeConfidenceSet

::: increment.results.LiftEstimates

::: increment.results.BreakoutEstimate

::: increment.results.BreakoutEstimates

::: increment.results.DailyMetricValue

::: increment.results.DailyMetricValues

::: increment.results.DailyLiftEstimate

::: increment.results.DailyLiftEstimates

::: increment.results.HeterogeneitySummary

::: increment.results.HeterogeneitySummaries

::: increment.results.SegmentEstimate

::: increment.results.SegmentEstimates

::: increment.results.SegmentRolloutResult

::: increment.results.RolloutRecommendation

::: increment.results.RolloutRecommendations

::: increment.results.RolloutSegment

::: increment.results.RolloutSegments

::: increment.results.PowerResult

::: increment.results.PowerCurvePoint

::: increment.results.PowerCurve

::: increment.results.SRMResult

::: increment.results.AllocationBand

::: increment.results.ExperimentHealth

::: increment.results.HealthCheck

::: increment.results.NotApplicable

::: increment.results.AbsorptionResult

::: increment.results.ClusterScore

::: increment.results.CateScoreState

::: increment.results.CateResult

Pass `include_evaluation_population=True` to CATE validation or targeting APIs
to retain the immutable evaluation roster and its actual base weights.
The default retains no identifiers. Read the snapshot from
`validation.evaluation_population`, or from `rule.validation.evaluation_population`
for fixed and selected rules. Selection captures only the outer evaluation split;
its overlap provenance is independent of the inner selection population.
Equal-cluster weights use retained cluster sizes after overlap trimming, before
policy selection. Snapshot rows, cluster identities, and weights stay aligned
through JSON serialization.

For synthetic validation,
`increment.simulate.cluster_dgp.evaluation_policy_truth(rule, population)` consumes
a saved rule and its `ClusteredCATEResult`. It returns exact policy truth
and the retained-population ATE, using the stored IDs and actual base weights.
Missing or mismatched evaluation rosters are refused, not reconstructed.
This is truth for the same retained population, not an independent evaluation batch.

::: increment.results.CateEvaluationPopulation

::: increment.results.CateValidation

::: increment.results.TargetingRule

::: increment.results.TargetingSelection

::: increment.results.MetricTrend

::: increment.results.SitewideImpact

::: increment.results.SitewideRatioImpact

## Advanced power (`increment.power`)

Specialized segment and heterogeneity solvers are advanced power entry
points:

::: increment.power.segment_pairwise_required_sample_size

::: increment.power.segment_pairwise_achieved_power

::: increment.power.segment_pairwise_minimum_detectable_effect

::: increment.power.joint_q_power_fixed

::: increment.power.joint_q_power_random

## Compliance sufficient state

::: increment.evidence.ComplianceArm

::: increment.evidence.ComplianceSummary

## Custom evidence providers (`increment.evidence`)

::: increment.EvidenceProvider

::: increment.SourceReference

Implement the primitive requests in the [provider guide](development/adding-an-estimator.md#custom-evidence-providers).
Capabilities are declared before reads; compound readout acquisition remains internal.

::: increment.evidence.BreakoutCell

::: increment.evidence.MomentRows

::: increment.evidence.ScalarEvidenceDeclaration

::: increment.evidence.EvidenceExecutionContext

## Saved runs (`increment.store`)

Use `ParquetResultsStore` for the
[save-and-reopen journey](guides/experiment-specifications.md), or
`WarehouseResultsStore` for warehouse-backed runs.

::: increment.store.ParquetResultsStore

::: increment.store.WarehouseResultsStore

::: increment.store.ResultsStore

::: increment.store.Run

::: increment.store.SavedRun

::: increment.store.RunHandle

::: increment.store.HistorySelector

::: increment.store.DecisionLog

::: increment.store.DecisionEvent

::: increment.store.DecisionReference

## Tables (`increment.tables`)

::: increment.tables.readout_table

::: increment.tables.estimates_to_readout

::: increment.tables.contrast_results_to_readout

::: increment.tables.trend_table

::: increment.tables.synthesis_table

::: increment.tables.track_record_table

::: increment.tables.shipped_impact_table

## Synthetic data (`increment.simulate`)

Generate example data or a logged policy trace without a warehouse.
These generators do not certify an analysis method's assumptions.

::: increment.simulate.Scenario

::: increment.simulate.simulate_raw_logs

::: increment.simulate.SwitchbackScenario

::: increment.simulate.simulate_switchback_panel

::: increment.simulate.simulate_logged_run

::: increment.simulate.simulate_logged_trace

::: increment.simulate.LoggedRun

::: increment.simulate.RewardModel

::: increment.simulate.true_policy_value

::: increment.simulate.run_end_to_end

::: increment.simulate.EvalResult

::: increment.simulate.run_switchback_end_to_end

::: increment.simulate.SwitchbackEvalResult

## Optional dashboard (`increment.dashboard`)

`increment.dashboard` is an optional presentation layer over one bound
experiment: a complete interactive four-tab dashboard, section-level
`mo.Html` helpers, and thin adapters over the public `run` results and
CoefTable APIs. Install it with `pip install
"increment[dashboard]"`; core Increment, estimation, power, and the
dataframe entry points never import marimo, CoefTable, or pandas
through this package. See the [dashboard guide](guides/dashboard.md) for
the caller-owned source/config/prepare/render recipe, supported experiment
shapes, and statistical disclosures.

::: increment.dashboard.DashboardConfig

::: increment.dashboard.DashboardSnapshot

`increment.dashboard.ExploreView` is the exported literal type
`"cumulative_lift" | "daily_values" | "cumulative_values" | "segments"`,
accepted by `load_explore` and `render_explore`.

::: increment.dashboard.prepare_dashboard

::: increment.dashboard.render_dashboard

::: increment.dashboard.dashboard_styles

::: increment.dashboard.render_header

::: increment.dashboard.render_health

::: increment.dashboard.render_results

::: increment.dashboard.render_metric_details

::: increment.dashboard.load_explore

::: increment.dashboard.render_explore

::: increment.dashboard.render_details

::: increment.dashboard.readout_csv

::: increment.dashboard.group_data_csv
