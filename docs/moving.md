# Moving from 0.1

0.2 is a new package under the old name: the calls are different, and there are fewer of them. This page has every public name of 0.1, with what you write now. "Not carried" has no counterpart; what to do instead follows it.

The first analysis of 0.1:

```text
experiment, reader = increment.from_frame(
    df, shape="summary", unit="user_id", group="variant", control="control", metrics=["revenue"]
)
result = increment.run(experiment, reader)
```

The same in 0.2:

```python
import increment as incr

result = incr.analyze(
    df, unit="user_id", arm="variant", control="control", metrics=[incr.mean("revenue")]
)
```

**Not ready to move?** Stay on 0.1 with `pip install "increment<0.2"`. Its pages are [here](https://github.com/kylejcaron/increment/tree/f0abbb2faed03c7d69fcda68566e39518435fda1/docs).

**Before you compare numbers,** read [what gives other answers](differences.md). The largest group that moves are conversions with fewer than about 2,100 events in an arm: their p-values and intervals come from a sharper exact test, so expect shorter intervals and some new findings.

**Files do not move.** A result, a plan, an artifact or a store saved by 0.1 is refused. Analyze the data again, or write the rows of 0.1 to a table with `result.to_frame()` before you upgrade.

**Five names stay and mean something else:** `Encouragement`, `Metric`, `Observational` and `Randomized` take other keywords, and `power` was a module and is a function.

**`increment`**

| 0.1 | 0.2 |
|---|---|
| `from_frame(df, shape="summary", unit=, group=, control=, metrics=, plan=)` then `run(experiment, reader)`; `Experiment`, `ExperimentReader`, `SourceReference` | `incr.analyze(df, arm=, control=, unit=, metrics=)`, one call; the keywords as a value: `incr.Spec` |
| `shape="panel"`, `exposure_date=`; `View.daily()`, `View.asof()`, `View.breakout(...)` | `date=`, `exposed=`; `trend="daily"`, `trend="cumulative"`, `by=`, one per call |
| `from_definitions`, `load_definitions`, `Definitions`, `ExperimentDefinition` | `incr.warehouse.load(path, con)`, or `incr.Exposures` in Python |
| a `metric_definitions:` block in the definitions, with a file of shared metrics | the same block, word for word; `incr.warehouse.load` reads it ([an example](guides/warehouse.md)) |
| `from_unit_day_artifact` | `exposures.units(spec)` written where you like, or `summary.save(path)` |
| `from_moments` | `incr.Summary.from_stats(stats, metrics=)`, or `incr.load(path)` of a saved summary |
| `from_switchback_frame`, `draw_switchback_schedule`, `SwitchbackObservationSchedule` | `design=schedule` in `analyze`; `incr.switchback.draw`; `incr.switchback.Schedule(law, log, units=, cycles=, control=)` |
| a switchback's `observations` in a warehouse with several rows for a step, which were summed, or for a conversion searched for an event | one row per step: a view with `SUM`, or `MAX` for a conversion, grouped by unit, cycle, period, step and arm ([the view](guides/switchbacks.md)); or each row's own time, `incr.switchback.Schedule(..., time=)` |
| `Metric`, `MetricSpec(type="mean", value_column=)` | `incr.mean(column)` and its siblings: the kind is the function |
| `Method`, `MethodSpec`, `CupedCovariate`, `CupedCovariateBinding`; `sensitivity_methods` | `covariate=`, `covariate_missing=`; a second metric with its own `name=` |
| `Winsorization(upper_value=, lower_value=)` | `cap=`, `floor=`. By percentile: not carried; [where the number comes from](guides/caps.md) |
| `AnalysisPlan`, `ExperimentMetric(margin=, margin_abs=)`, `MultiplicitySpec` | `role=`, `margin_lift=`, `margin_diff=` on the metric; `fdr=`, `segment_correction=`, `segment_fdr=` in the call |
| `Design`, `Randomized(control_group=, allocation_scheme=)` | `control=` in the call; `incr.Randomized(allocation=, scheme=, cluster=)` |
| `Encouragement`, `UptakeSpec`, `ExclusionRestriction` | `incr.Encouragement(uptake=, uptake_days=, exclusion="<why>")` |
| `Observational`, `AdjustmentSet`, `IdentificationGate` | `incr.Observational(adjust=, method=, min_overlap=, max_imbalance=)` |
| `InferenceSpec(kind="always_valid")`, `"asymptotic_mean"` | `incr.Sequential(method="exact")`, `"asymptotic"` |
| `RunResult`, `render` | `incr.Result`, `print(result)` |
| `Runnable`, `runnable` | `incr.Spec(...)` refuses what cannot run, before there is data |
| `EvidenceProvider` | not carried; reduce your source to `incr.Summary.from_stats` |
| `__version__` | `incr.__version__`, of an editable install too, and `"unreleased"` from a checkout that is not installed; `result.provenance["release"]` says which release made a result |
| `UnverifiedWarehouseWarning` | not carried |

**`increment.estimators`, `increment.power`**

| 0.1 | 0.2 |
|---|---|
| `Baseline(mean=, var=)`, `Baseline.from_proportion`, `SummaryStats` | `incr.Baseline.mean(mean, sd)`, `incr.Baseline.conversion(rate)`, `incr.Baseline.from_data` |
| `required_sample_size`, `achieved_power`, `minimum_detectable_effect`; `PowerDesign`, `ArmPlanningProcedure`, `AnalysisAxes`, `FamilyPolicy`, `MetricCapabilities`, `PlanningFamilyExpansion`, `RelativeDecisionPolicy`, `FixedInference`, `Assignment`, `ParallelAssignment` | `incr.sample_size`, `incr.power`, `incr.mde`, with a `spec` and `metric=` for the test |
| `power_curve`, `PowerCurve`, `PowerCurvePoint`; `PowerResult` | a loop over `incr.power`, with `traffic=` and `weeks=` for one by week; `incr.Plan` |
| `units_per_week`, `duration_days`, `expected_duration_days` | `traffic=incr.Traffic.weekly(<units new to the experiment a week>)`, or `incr.Traffic.from_data`; `Plan.days`, in whole weeks with the wait for the window, and `Plan.days_expected` |
| `segment_pairwise_required_sample_size`, `segment_pairwise_achieved_power`, `segment_pairwise_minimum_detectable_effect`; `joint_q_power_fixed`, `joint_q_power_random` | the same three solvers on `incr.heterogeneity.Pair`; `incr.heterogeneity.test_power` |
| `switchback_required_blocks_or_units`, `switchback_achieved_power`, `switchback_minimum_detectable_effect`, `switchback_profile_plan`; `SwitchbackBaseline`, `SwitchbackWindowBaseline`, `SwitchbackTrajectoryBaseline`, `SwitchbackConversionBaseline`; `SwitchbackPowerResult`, `SwitchbackWindowPowerResult`, `SwitchbackProfilePlan`, `ContrastDecisionProcedure`, `ProspectiveAssumptionProvenance` | the same three solvers on a baseline of `incr.switchback.Baseline` or `incr.Baseline.from_data(pilot, metric, design=schedule)`; `incr.switchback.SwitchbackPlan` |
| `switchback_schedule_refusal_probability` | `incr.switchback.unusable_chance` |
| `UnitCycleVarianceEnvelope`, `UnitCycleTApproximation`, `UnitCycleReference`, `unit_cycle_power_lower_bound`, `UnitCyclePowerLowerBoundResult` | not carried: they rest on a variance bound nobody can state; use a shared schedule or a coin when you have one unit |
| `SwitchbackAssignment`, `SwitchbackWindow`, `SwitchbackCalendar`; `FixedCountOrder`, `IndependentBernoulliOrder`, `SharedScheduleOrder`, `BernoulliWindowOrder`; `ParallelStudyEnvelope`, `SwitchbackStudyEnvelope`, `StudyEnvelope` | `incr.switchback.FixedCount`, `incr.switchback.Paired(shared=False)`, `Paired(shared=True)`, `incr.switchback.Coin`, each with `washout=`, `observe=`, `first_step=`, `step_length=` |
| `UnitComparison`, `PairwiseComparison`, `ComparisonResult`, `ComparisonResults`, `ComparisonUnavailable` | `incr.custom(column, fn)`; the function returns a dict |
| `impute`; `absorb_factor` | `missing=`, `covariate_missing=`; `covariate="store_id"` |
| `moments_from_summaries`; `to_frame` | `incr.Summary.from_stats`; `result.to_frame()` |
| `Normal`, `StudentTPrior`, `MixturePrior`, `RelativeLiftPrior` | `incr.bayes.Normal`, `StudentT`, `Mixture`, on the lift; `on="log_ratio"` for a bare `Normal` of 0.1 |
| `AlwaysValid`, `AsymptoticMean`, `SequentialModel`, `SequentialRegistration`, `SequentialCell`, `ScalarMeanModel`, `PredictivePrior`, `JointReveal`, `SequentialCompliancePolicy`, `sequential_definition_id`, `synthesise_metric`, `frame_observation_mapping` | `incr.Sequential` and the metrics' roles |
| `capture_sequential_snapshot`, `estimate_sequential`, `snapshot_from_json`, `SequentialSnapshot`, `declare_sequential_freeze`; `AsymptoticSequentialResult`, `AsymptoticSequentialEvidence` | `look.save(path)`, `incr.analyze(data, previous=incr.load(path), freeze=[...])`; the rows of the look |
| `PredeclaredAdjustment`, `fit_predeclared_adjustment` | not carried; subtract the adjustment and pass the column |
| `sample_ratio_mismatch`, `allocation_posterior_bands` | `result.sample_ratio`, `incr.health.arm_sizes`; `incr.health.by_day` |
| `confounding_sensitivity` | `incr.observational.sensitivity(result)` |
| `estimate_cate`, `Covariate`; `validate_cate`, `ClusterBootstrap`; `select_targeting_rule`, `targeting_rule` | `incr.targeting.fit`; `incr.targeting.validate`; `incr.targeting.rule` |
| `sitewide` | `incr.sitewide.impact` |
| `segment_heterogeneity`, `segment_contrast`, `segment_rollout_recommendation` | `incr.heterogeneity.test`, `.contrast`, `.rollout` |
| `select_exploratory_family`, `exploratory_family_exclusion` | not carried; give the metrics `role="secondary"` in one call |
| `estimate_policy_contrast`, `LoggedTrace`, `PolicyRegistry`, `TabularPolicy` | `incr.logged_policy.compare`, `.read`, `.Table` |
| `MetricTrends` | not carried; one group-by on the events table |

**The other modules**

| 0.1 | 0.2 |
|---|---|
| `increment.frame`: `FramePanelSource`, `FrameSwitchbackSource`, `FrameTotalsSource`, `SwitchbackAssignmentDiagnostic`, `coerce_metrics`, `from_switchback_panel`, `from_unit_panel`, `from_unit_summary`, and the names in the tables above | `incr.analyze(df, arm=, control=, unit=, metrics=)` |
| `increment.semantics`, every name | `incr.warehouse.load(path, con)`, or `incr.Exposures` in Python |
| `increment.errors`: `InvalidRequestError`, `CapabilityError`, `UnsupportedRequestError`, `DefinitionError`, `WireFormatError`, `IdentificationError`, `CodedError` and every other name; the same names in `increment.estimators` | `incr.IncrementError` with `.code`, `.route`; `InvalidRequestError` is `incr.InvalidArgument`, `CapabilityError` and `UnsupportedRequestError` are `incr.Unsupported`, `DefinitionError` is `incr.InvalidDefinition`, `WireFormatError` is `incr.InvalidData` or `incr.StaleArtifact`; `IdentificationError` is `incr.InvalidData`. Warnings are `result.notes` |
| `increment.results`, every name | the columns of a row: `row.lift`, `row.lift_lower`, `row.diff`, `row.control`, `row.n_treatment`, `row.reason`, `row.finding`; the answers of `incr.heterogeneity`, `incr.targeting`, `incr.sitewide`, `incr.health` and `incr.logged_policy` have their own |
| `increment.assignment`: `compile_allocation(config).decide(...)`, `AllocationEvaluator`, `Decision`; `Membership`; `bandit_weights`, `BanditWeights` | `incr.assignment.compile(config).assign(...)`, `.assign_all(...)`, `.arms(...)`; `.holdout(...)`; `incr.assignment.bandit_weights` |
| `increment.dashboard`: `prepare_dashboard`, `render_dashboard`, `dashboard_html` and every other name | `incr.dashboard.show(data, spec, by=)`, `incr.dashboard.html(..., path=)`; `css=` for a look of your own; the Report has every number as CSV |
| `increment.store`: `ParquetResultsStore`, `WarehouseResultsStore`, `ResultsStore`, `Run`, `RunHandle`, `HistorySelector`; `DecisionLog`, `DecisionEvent`, `DecisionReference` | `incr.Store(folder)`, `incr.Store(con, schema=)` with `.save`, `.load`, `.runs`, `.history`; `.save(..., decided=, decided_by=)` |
| `increment.artifacts`, every name | not carried; `exposures.units(spec)` gives the table to write, `summary.save(path)` the totals |
| `increment.digest`, every name | not carried; nothing takes a digest |
| `increment.evidence`, every name | not carried; `incr.Summary.from_stats`, or an Ibis table |
| `increment.overlap`, `increment.query.overlap`, every name: `analyze_overlap`, `simulate_overlap`, the interaction scan, plans, feeds and captures | `incr.overlap.analyze`, `.scan`, `.simulate`, on one table with a column per experiment |
| `increment.query`: `panel_sql`, `summary_sql`; `build_panel_for_metric` | `incr.warehouse.sql(exposures, spec)`; `exposures.units(spec)` |
| `increment.tables`: `readout_table`, `estimates_to_readout`, `contrast_results_to_readout`; `trend_table` | `print(result)`, `result.to_frame()`; not carried, as `MetricTrends` |
| `increment.simulate`, every name | not carried; the generators serve this package's own tests |
| `increment.workflows`: `srm`, `health_check`, `trigger_rates`, `unit_counts`; `allocation_history`; `assignment_diagnostic` | `incr.health.check`; `incr.health.by_day`; `incr.switchback.check` |
| `planning_baseline`; `breakout_summaries`, `factor_summaries`, `export_moments`; `capture_sequential`, `sequential_snapshot` | `incr.Baseline.from_data`; `incr.summarize(data, spec, by=[...])` and `.save`; a look and its `.save` |
| `metrics`, `available_metrics`, `experiment_definition`, `compiled_decision_plan`; `materialize` | `definitions.metrics`, `definitions.spec(name)`; not carried, nothing is written to a warehouse but by `incr.Store` |
