# API Reference

Use `increment` for workflow entry points and caller-authored configuration.
Receive-only result types are in `increment.results`; specialized power solvers
are in `increment.power`.

## Start here

::: increment.from_frame

::: increment.from_switchback_frame

::: increment.draw_switchback_schedule

::: increment.load_definitions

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

::: increment.estimators.UnitComparison

::: increment.estimators.PairwiseComparison

::: increment.estimators.ComparisonResult

::: increment.estimators.ComparisonUnavailable

::: increment.estimators.ComparisonResults

::: increment.Definitions

`increment.__version__` reports the installed package version.

`Experiment` is the immutable execution specification. `ExperimentDefinition`
is the experiment declaration written in definitions and returned by
`increment.workflows.experiment_definition`; custom evidence providers use it
for experiment metadata.

::: increment.ExperimentDefinition

## Assignment

Use `increment.assignment.compile_allocation(config)` to validate and freeze
a local allocation configuration. Its `AllocationEvaluator` returns a
`Decision` from `decide(target, unit_id)` and a `Membership` record from
`holdout_membership(holdout_key, unit_id)`. Both records are JSON-compatible
and omit the unit ID. See the [examples and deployment guide](guides/assign-experiments.md)
and the [exact configuration and record fields](reference/assignment-protocol-v1.md).

`increment.assignment.bandit_weights(arms, minimize=..., require=...)` turns
each arm's results so far and a goal into arm weights. It returns
`BanditWeights`, a plain dictionary whose `arms` and `revision` go into
`compile_allocation`. See [Steer traffic with a bandit](guides/bandit-weights.md).

## Overlapping experiments

Use [`increment.overlap`](guides/overlapping-experiments.md) to explore effects
across configured experiments, or to analyze a separately registered launch
question. Automatic reports derive outcomes from existing definitions and raw
facts; manual captures retain their original plans and archives.

### Interaction discovery

For a configured experiment and its ordinary definitions reader:

- `InteractionTable(table, covered_from, roles={})` identifies one native
  `(catalog, schema, table)`, its earliest coverage, and optional column renames.
- `InteractionHistory(source_id, unit_namespace, eligibility, decisions,
  deliveries, archives)` maps the four original history tables once.
- `prepare_interactions(experiment, reader, *, history, cutoff,
  combinations=())` prepares a dashboard attachment. Pass it as `interactions=`
  to `increment.dashboard.prepare_dashboard`.

Build the reader with
`from_definitions(..., source_snapshot_evidence=SourceSnapshotEvidence(cutoff, watermarks))`;
import `SourceSnapshotEvidence` from `increment.artifacts`. Coverage keys and a
[complete runnable example](reference/overlap-warehouse.md#prepare-reports-from-shared-history)
show how to reuse one mapping for four focal dashboards. `combinations` is a
tuple of explicitly chosen, ordered tuples of three to five configured
experiment names, with the focal experiment first. It is not an all-subset
search. No caller-built pair claims, launch plans, outcomes, or publication
manifests are needed.

This route supports native, local, file-backed DuckDB opened read-only,
independent binary assignment, a fixed date, and compatible ordinary mean
or conversion recipes. It leaves the reader open. Choose the configured
family without inspecting analyzed outcomes; see
[adjustment and limitations](reference/dashboard-output.md#interaction-family-and-intervals).

::: increment.overlap.InteractionTable

::: increment.overlap.InteractionHistory

::: increment.overlap.prepare_interactions

### Replay a manually archived scan

Use the following calls when you already have registered pair plans and
published archive receipts. They remain a separate manual route:

1. Identify each archived assignment revision with `ExperimentIdentity`.
   Describe its active dates, unit, arms, and assignment archive in an
   `InventoryEntry`. Use `FocalStudy` to specify the focal entry and the
   common eligibility and enrollment rules.
2. Call `freeze_interaction_scan` with the source's outcome-free
   `InteractionInventory`, the focal study, the `OverlapMetric` definitions,
   the window, cutoff, and family error budget. Set each metric's
   `definition_sha256` with `interaction_metric_sha256` on its metric
   declaration from `increment.load_definitions`.
   If the saved metric says higher or lower is better, use the corresponding
   `OverlapMetric.better`. For a neutral metric the dashboard shows direction
   without judging it. Save the plan ID before inspecting outcomes.
   Changing the metric list creates a different family; it does not rerun
   the same test. To show fewer metrics, filter what the dashboard displays
   without rebuilding the scan.
3. At the fixed cutoff, call `capture_interaction_scan` with the frozen plan,
   the independent `ObservedInventory` from the same source (or `None` when
   not captured), and `evidence_by_study`, a mapping from study ID to original
   `OverlapEvidence`. Use `capture_overlap_warehouse` on the original four
   tables, or restore the evidence with
   `OverlapEvidence.from_json(payload, expected_sha256=...)`. Missing pair
   inputs remain visible as unavailable.
   Current pair evidence requires the original registered pair plan, including
   its primary claim. Do not write a claim after the fact to make an archive
   usable. Leave a pair unavailable if that original record is missing.
4. Publish the original inputs in one immutable DuckDB file. Before
   checkpointing, add one native row to `main.increment_interaction_generation`
   with `version = 1` and a `generation_id` unique to that publication.
   Publish a separate `SourceGenerationManifest` from the archive owner's
   input mapping: the inventory source ID, generation ID, file SHA-256,
   cutoff, frozen `plan.plan_id` and focal `experiment.hash()`.
   Record the archive owner's `observed_inventory.roster_sha256` as
   `observed_inventory_sha256`. This includes the entries and their coverage,
   not their display names. The hash checks what was published; it does not
   prove the source recorded every experiment. For an older manifest, publish
   that hash from the original archive or pass `observed_inventory=None`
   and report coverage as unknown.
   Use `interaction_duckdb_fact` on each qualified focal table for
   `focal_assignments`, `focal_exposures` if exposures use a separate table,
   and the `(metric name, SourceFact)` entries in `focal_outcomes`. Record each
   original pair input as a `StudyFeedFact`:
   study ID, role, and a `SourceFact` with the qualified coordinate and the
   digest in the receipt's `duckdb-rows-v1:` feed version.
5. Open that DuckDB file read-only and build the focal experiment and reader
   with `increment.from_definitions`. Construct
   `InteractionDuckDBSource(experiment, reader, manifest)` from the published
   manifest, not a new map inferred from an arbitrary pair receipt.
   Call `bind_interaction_scan(capture, source=source)` to verify the inputs
   and evaluate the scan once. Pass its return value as `interactions=`
   to `increment.dashboard.prepare_dashboard`.
   Use `increment.dashboard.dashboard_html(experiment, snapshot=snapshot)`
   to save the prepared dashboard without an open connection.

Use `analyze_interaction_scan(capture)` for standalone exploratory inference
without dashboard binding. It assumes the family was fixed before inspecting
outcomes and cannot independently verify inventory completeness. It does not
return the verified attachment required by `prepare_dashboard`. For new
configured reports, use `prepare_interactions` above instead.

#### Register comparisons of three to five experiments

For the manual archive route, use `InteractionCombination` to list two to four
other binary experiments in the order you want to show them. The dashboard
experiment is implicit and comes first; the last experiment is the one varied
in **Change in interaction**.
Publish a `CombinationRegistration` before entry with these sets, the scan's
`scope` and `metrics`, and `registered_at`. Pass it as
`combination_registration=` to `freeze_interaction_scan`.

Put the registration's `registration_id` in the observed inventory as
`combination_registration_sha256` and in the sealed file's native
`main.increment_interaction_combination_registration` table alongside the
original `registered_at` timestamp. Without both receipts the dashboard can
show estimates, but not adjusted intervals or detections.

In `SourceGenerationManifest.combination_feeds`, publish one `CombinationFeed`
per set with the same ordered candidates and two native table fingerprints:

- `roster`: `unit_id` and a string `assignment` of zeroes and ones in the
  registered order, one row per jointly eligible assigned unit.
- `outcomes`: `unit_id`, `metric`, `definition_sha256`, nullable floating-point
  `value`, and nullable `finalized_at`. Use UTC timezone-aware microsecond
  timestamps. A finalized zero is an outcome; an absent row is missing and
  an unfinalized row is pending.

Publish each joint roster from the original assignments at common entry. Each
unit and its two relevant assignment flags must match the original
focal–candidate evidence for **every** candidate in the set. The joint roster
may be smaller than a pair's roster, but cannot include unrelated accounts
or switch their groups. If original pair evidence is missing, omit the joint
feed; its scheduled comparisons stay visible but unavailable. These checks
do not prove that the assignments were independent or that the roster is
complete.

The bound scan's `combination_evidence_sha256` identifies the selected joint
inputs and registration status, including when no joint feeds were supplied.
It is separate from the focal receipt. `analyze_interaction_scan` without a
sealed source shows the registered joint rows as unavailable. Automatic
preparation instead derives explicit joint cells from the shared original
history; see the [worked setup](reference/overlap-warehouse.md#complete-synthetic-example).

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
- `increment.errors` for errors and warnings callers catch;
- `increment.assignment` for optional deterministic assignment and holdout records;
- `increment.overlap` and `increment.query.overlap` for the registered
  two-experiment workflow, interaction discovery, and verified DuckDB inputs;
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
| Core | Pydantic 2.14.2, packaging 24.0, NumPy 2.5.4, SciPy 1.18.1, Narwhals 2.28.0, PyArrow 26.0.0 (25.0.0 excluded); PyYAML 6.0.1 on Python 3.12, 6.0.2 on 3.13, and 6.0.3 on 3.14 and newer |
| `warehouse` extra | Ibis 12.0.0 on Python 3.12–3.14; SQLGlot `>=30.14,<30.18` (the verified compatible warehouse-extra range) |

The `demo` and `metric-definitions` selections also require PyYAML 6.0.3, because `increment-metrics` requires `pyyaml>=6.0.3`. Installs without extras use the core PyYAML floors above, which the core-only floor session installs and checks. The `demo` extra also requires DuckDB 1.3.1 or newer on Python 3.12–3.13 and 1.4.3 or newer on Python 3.14, because DuckDB 1.2.x fails the DuckDB smoke test with Ibis 12.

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

- `aggregation: count_distinct` on a mean, a quantile or a ratio part of a warehouse experiment
  counts the different raw values in each user's window. 0.1.0a6 and before counted different
  daily sums: five items a day against two read 0% where the effect is +150%. Run such
  experiments again; saved results keep the old numbers. Unit-day artifacts refuse such metrics
  with `artifact.evidence.unavailable`. See
  [what it counts](guides/metric-types.md#mean) and
  [what happens to saved files](reference/release-history.md#corrected-results-segments-covariates-and-planned-sizes).
- The verdict of a clustered metric whose control average is below zero is no longer reversed.
  Read such verdicts from 0.1.0a6 and before again; their effects and intervals were right.
- A covariate that the metric itself measures is refused with `cate.covariate.is_outcome` for
  CUPED, observational and factor adjustment: its value column, a ratio's numerator or
  denominator, the uptake column, or on definitions a `static` property on the aggregated
  column. Such a covariate removed the effect: a true -9.9% read -0.17%. Use a column recorded
  before the experiment.
- A breakout of a `from_frame(shape="summary")` metric with `missing="skip"` and
  `Method.cuped_multicovariate` leaves out units without a value. Each segment's fit counted
  them as 0, so its effect and interval were wrong, once in sign; unsegmented results are
  unchanged.
- In a breakout, what one arm measured no longer moves the other arms' rows. With
  `Method.cuped_multicovariate`, an arm whose average in a segment was zero or negative was left
  out of the fit all arms share, so the other arms' effects and intervals there were wrong: a
  standard error read 0.25 where the segment analyzed alone gives 0.39. That arm's own row is
  still unavailable. An arm with one unit in a segment, none with a value, or an average at or
  below zero no longer takes the other arms' `Method.cuped` rows, or the whole breakout, with it;
  nor does an arm in which nobody converts. This holds under Bonferroni with a prior too, where an
  arm with one unit left the other arms' `Method.cuped` rows without a result.
- A sample size, power or smallest effect planned from a pilot credits CUPED only when CUPED is
  the pilot's decision method. A pilot that listed it as a sensitivity method was sized as if it
  decided: 214 users per arm where 744 are needed. Declare CUPED as the `decision_method` to plan
  on it.
- Switchback pilots can be sized by stores or by duration. `switchback_required_blocks_or_units`
  and `switchback_minimum_detectable_effect` accept a `SwitchbackTrajectoryBaseline` or
  `SwitchbackConversionBaseline` and answer by simulation. On an independent schedule,
  `units=` fixes the stores and the answer is cycles per store, `cycles=` fixes the cycles and
  the answer is stores, and neither keeps the pilot's cycles; a shared schedule answers in
  blocks. `switchback_minimum_detectable_effect(n, pilot, plan, cycles=...)` gives the smallest
  effect `n` stores detect. With no `arm`, every treatment arm must reach the target. Cycles
  beyond (or short of) the pilot's are drawn whole, with replacement, from each store's own
  pilot cycles, which assumes a store's cycles are interchangeable; conversion windows are
  drawn independently at any length. The answer is a `SwitchbackPowerResult` with new optional
  fields: `status`, `power_lower` and `power_upper` (simultaneous Monte Carlo bounds at 4,096
  simulated experiments), `bracket`, `points` (the reported designs per arm, as `GridPoint`
  rows), `size_axis` (`units`, `cycles` or `blocks`), `assumption` (`pilot_cycles`,
  `resampled_cycles` or `independent_windows`), and, when no size up to the search's largest
  reaches the target, status `ceiling_reached` with `limit`, `limit_kind` (`search_bound`,
  `window_budget` or `effect_domain`) and a `route`. Before the reported simulation, the search
  places the crossing to within ten percent (one store, cycle or block for small sizes, and ten
  percent of the effect for the smallest detectable effect): `bracket` holds the last value
  placed below the target and the first placed at or above it. The answer is the smallest of up
  to three reported values, the placed crossing and about five and fifteen percent above it,
  that attains the target. The search stops at 1,000 stores, eight
  times the pilot's cycles or blocks, or the simulator's window budget, whichever is smaller;
  these bound the search, not the designs the analysis accepts. The search starts at two
  stores, cycles or blocks. `power_kind` reads
  `model_based_joint_admission_and_rejection` for these results. Giving both `units=` and
  `cycles=`, either on a shared schedule, or either with a `SwitchbackBaseline` or
  `SwitchbackWindowBaseline` refuses with the new code `power.switchback.size` (reason
  `size_axis_unsupported`), whose route names the axis that works.
  `switchback_profile_plan(..., cycles=...)` simulates every grid size with that many cycles
  per store (a shared schedule refuses it with `power.switchback.size`), and
  `SwitchbackProfilePlan.to_frame(backend=None)` returns one row per arm, stores, cycles and
  effect with `power`, `power_lower`, `power_upper` and `status`. `GridPoint` gains `units`
  and `cycles`. Printing such an answer
  shows it in a few plain lines: the answer with its unit (a smallest effect names its metric,
  to three significant digits), the power with its simulation error and what the simulation
  assumed; without
  an answer, it says why and what to try next.

- Several-arm switchbacks are analysed on the same terms as two-arm ones: any mix of control
  and treated periods, number of treatment arms, number of primary metrics, plan alpha, size,
  metric kind and coin-flip probability. Each control–treatment pair is analysed as its own
  two-arm design on the periods where only those two arms run. A pair or metric is refused or
  unavailable only when its data cannot answer, with the two-arm codes: too few stores, blocks
  or windows, no window for the pair, a zero standard error, a weak ratio denominator, or too
  few windows to adjust by a forecast. When a comparison has fewer than 14 independent repeats
  (blocks on a shared schedule, store-cycles on a unit schedule, windows on a coin flip), its
  rows say in an advisory's message, and once in the run's printout naming the comparison, that it rests on few
  independent repeats, so a few unusual periods can sway it. Each pair's percent lift is shown
  wherever its own interval can be computed. Experiment JSON is unchanged.

- Switchback planners take the future study's plan instead of a hand-built decision rule:
  `switchback_achieved_power(n, delta, baseline, plan=None, *, metrics=None, arm=None)`,
  `switchback_minimum_detectable_effect(n, baseline, plan=None, *, metrics=None,
  target_power=0.8, arm=None)`, `switchback_required_blocks_or_units(delta, baseline,
  plan=None, *, metrics=None, target_power=0.8, arm=None)` and
  `switchback_profile_plan(baseline, plan=None, *, metrics=None, sizes, effects, ...)`. The
  positional `procedure` argument is removed (a pre-1.0 cutover): pass the `AnalysisPlan` and
  metric declarations the study will run with, and the planner compiles the baseline's metric's
  rule with the analysis's own code. `plan=None` plans as an analysis without a plan, and
  `metrics=None` declares the baseline's metric alone. `target_power` now defaults to 0.8 on
  every switchback planner. The results' `procedure` is that compiled rule, so for several
  treatment arms `procedure.alpha` is the per-arm level (the plan alpha split across the
  primary metrics and the arms), where it used to hold the metric's level before the split.
  A plan whose rule a planner cannot follow refuses with `power.switchback.plan` (including a planned metric declared as a ratio over a pilot recorded as measuring totals, or the reverse), which replaces
  `power.switchback.procedure`; a window pilot read with a forecast adjustment now refuses with
  `power.switchback.baseline`. `ContrastDecisionProcedure` stays exported as the type of those
  results' `procedure`. See the [planning reference](reference/planning-methods.md#switchback-contrasts).

- Switchback results report percent lift for unadjusted means and conversions, on both the
  dataframe and warehouse routes. `ContrastResults.to_frame()` adds `lift`, `lift_lb`,
  `lift_ub`, `mean_control` and `relative_unavailable_reason` and keeps `estimate`, `lb` and
  `ub`. Switchback readouts put percent lift in `lift`, `lower` and `higher`, and the additive
  effect in `abs_diff`, `abs_lb` and `abs_ub`. This replaces the additive effect in `lift` for
  switchback rows, a pre-1.0 column change. Rows without a percent point (ratio, forecast-adjusted,
  nonpositive control or zero denominator) keep `lift` empty and show the additive effect.
  Readout rows carry `coverage_alpha`, the noncoverage budget of the displayed interval (2α for a
  one-sided bounded percent set). When a switchback row has a percent point but no percent bounds, `coverage_alpha` is the budget of the additive interval (`abs_lb`, `abs_ub`), not a percent interval. The dashboard card shows percent lift, or the additive effect
  when there is no percent point. Ratio and CUPED-adjusted rows, and dataframe rows with a declared
  variance envelope, carry `estimation.contrast.percent_lift_unavailable`. A warehouse declared
  variance envelope and a relative margin are refused. Saved results read as `not_recorded` until
  they are run again. `source_snapshot_id` is unchanged; result payload digests change for new
  runs. The switchback planner gains `mde_relative` and `relative_bounds_probability` for a
  baseline that records `mean_control` and `sd_control`, such as a pilot-fitted
  `SwitchbackBaseline`. Without a control level, `SwitchbackPowerResult` reports `not_requested`
  in `mde_relative_unavailable_reason` and `relative_bounds_probability_unavailable_reason`.

- November audit repairs: corrected contrasts, variances and planning numbers;
  new refusals for requests whose answer depended on input order, rounding or
  dropped rows; time-zone-independent warehouse windows and periods. Upgrade
  steps that need action: Ibis 12.0.0 or newer for `increment[warehouse]` and
  `increment[demo]`; warehouse and artifact sequential checkpoints are now
  version 3, so continue an earlier one only on the release that wrote it;
  pass `HistorySelector.contrast` as an ordered `(control, treatment)` pair
  (joined strings are deprecated and removed in 1.0.0). The full list is in
  the [November audit repair notes](reference/release-history.md#november-audit-repairs).

- Warehouse definitions and published unit-day artifacts now warn when a
  scalar CUPED covariate with `missing="impute"` or `missing="zero"` has
  missing values, as dataframes already did. The warning
  (`frame.validation.metric_covariate_missing_imputed`) reports the missing
  count in each arm. Estimates are unchanged.

- Per-window coin-flip switchbacks: `BernoulliWindowOrder(probability_treated, independence_unit)`
  gives each window its own coin, through `from_switchback_frame` and the warehouse switchback
  declaration. Estimates are per store per window over kept units with at least two windows in
  each arm; `excluded_units` counts the dropped units, and `readouts.switchback.excluded_units`
  warns about them. `readouts.switchback.few_minority_windows` warns below 40 windows in the
  smaller arm. Forecast-adjusted metrics fit one forecast slope per arm, shared across units, so
  adding units shrinks the bias from estimating it. They need no more windows per unit than that,
  except that a shared schedule or a single kept unit needs three windows in each arm. See
  [per-window forecast adjustment](reference/switchback-inference.md#per-window-forecast-adjustment).
- Planning: `SwitchbackWindowBaseline` (with `from_control_windows` for recorded untreated
  history) and `SwitchbackWindowPowerResult`. `switchback_achieved_power`,
  `switchback_minimum_detectable_effect` and `switchback_required_blocks_or_units` accept the
  baseline, and `planning_baseline` returns it for a per-window pilot. Period and step may be
  omitted for this law (one step per window); an omitted allocation is derived as
  `{control: 1 - p, treatment: p}`. A ratio metric is the ratio of each arm's totals across units,
  weighted by each unit's share of windows; its interval coverage is not calibrated. See
  [per-window ratios](reference/switchback-inference.md#per-window-ratios).
  `SwitchbackWindowBaseline` gains `mean_control` from a pilot with a positive control level and a non-ratio metric. `SwitchbackWindowPowerResult` gains `mde_relative` and `relative_bounds_probability`, with `mde_relative_unavailable_reason` and `relative_bounds_probability_unavailable_reason`; without a control level these report `not_requested`.

- Per-window percent lift: a `BernoulliWindowOrder` switchback reports `lift`, `lift_lb` and
  `lift_ub` for unadjusted means and conversions, on both the dataframe and warehouse routes,
  with the same fields as the other switchback designs. Its bounds are the Fieller set over the
  window moments of each kept series. Window ratio and forecast-adjusted rows keep `lift` empty with
  `estimation.contrast.percent_lift_unavailable`; their additive effect is unchanged. See the
  [percent of the control level](reference/switchback-inference.md#percent-of-the-control-level)
  reference.

- Several-arm per-window coin-flip switchbacks: `BernoulliWindowOrder(probability_treated={arm: p, ...})`
  gives each treatment arm its own probability; control takes the rest. Planning sizes each arm against
  control from its own pair (`planning_baseline`, `switchback_achieved_power`,
  `switchback_minimum_detectable_effect` and `switchback_required_blocks_or_units`), and each
  treatment arm reports its own counts. `SwitchbackWindowBaseline.from_control_windows` plans one
  treatment arm only; a several-arm law refuses with `power.switchback.baseline` and reason
  `several_arm_history`, and its route is a coin-flip pilot with `planning_baseline`. Each pair
  is analysed on its own windows, on unit or shared schedules. The
  warehouse switchback declaration does not yet analyse a per-arm window law; it refuses with
  `source.frame.switchback.assignment` and reason `per_arm_probabilities`, and its message and
  route name `from_switchback_frame`.
- Multi-arm fixed-count schedules: `draw_switchback_schedule` draws one uniform
  arrangement per independent cycle and redraws until every control–treatment pair has
  support. `switchback_schedule_refusal_probability(..., arm=None)` computes the exact
  design-level chance that any pair lacks support when the deterministic work limit permits;
  `arm="B"` computes one pair's chance. If the design-level calculation exceeds its cap, the
  refusal uses `power.switchback.n` and carries rigorous `lower` and `upper` probability
  bounds. A pair calculation over its cap also refuses with `power.switchback.n`. A
  one-treatment-arm mapping follows the uncapped exact two-arm calculation.

- Multi-arm switchbacks with three or four treatment arms: `from_switchback_frame` and the
  warehouse switchback declaration analyse mean, conversion, ratio and forecast-adjusted
  (CUPED) metrics; see the [switchback guide](guides/switchback.md). Designs with one treatment arm are unchanged.

- Switchback calendars: `SwitchbackCalendar` (from `increment.estimators`) and
  `SwitchbackAssignment(calendar=...)` place timestamped events into steps through
  `from_switchback_frame(..., timestamp=..., schedule=...)` and the warehouse switchback
  declaration (`assignment.calendar`, `columns.timestamp`). Events outside the horizon are
  counted in `assignment_diagnostic` (`events_before_start`, `events_after_end`).
  `draw_switchback_schedule` (from `increment`) draws a seeded schedule log that carries its
  assignment and identification, so `from_switchback_frame` takes `identification` and
  `assignment` as optional when given that schedule. `SwitchbackWindow(burnout_steps=...)`
  discards steps before a scheduled switch and reports `burnout_steps` and `burnout_rows`
  when nonzero. A warehouse switchback under a calendar admits `aggregation: count` on a fact
  with `column: null`, which counts the event rows in each step. New codes:
  `source.frame.switchback.calendar` and `definition.assignment.calendar`;
  `source.frame.switchback.observation_design` and `source.frame.switchback.columns` gain
  reasons, and so do `source.frame.switchback.schedule` (`no_supported_draw`) and
  `source.frame.switchback.assignment` (`no_schedule_draw`,
  `fixed_count_orders_exceed_draw_space`, `control_not_an_arm`,
  `positions_differ_from_arm_total`). Existing declarations and
  their hashes are unchanged.

- `from_switchback_frame(..., schedule=...)` with a schedule from `draw_switchback_schedule`
  takes `unit`, `cycle`, `period` and `group` as optional; omitted ones name the schedule's
  columns, and a passed name still wins. A per-window coin flip still reads an omitted `period`
  as one period per window. Without a drawn schedule, omitting `unit`, `cycle` or `group`
  refuses with `source.frame.switchback.observation_design` naming the field, where it raised
  `TypeError` before. Existing calls and their hashes are unchanged.

- Switchback refusal order: `overlapping_roles` is now reported after the step-role and
  period refusals, so a declaration with several problems reports the earlier one first.
  Under a calendar the timestamp column counts as a role: naming it also as unit, cycle,
  period or group refuses with `overlapping_roles`.

- Configured interaction reports can be prepared from shared original history
  with `prepare_interactions`; registered archive and launch tools remain
  separate. See the [combined repair notes](reference/release-history.md#interaction-preparation-and-related-corrections).
- Interaction tables use the selected dashboard palette in Explore and Report,
  including readable row backgrounds and text in dark mode.
- Warehouse definitions can declare a switchback experiment:
  `design: {mechanism: switchback, ...}` names the roster, assignment log and
  observations relations, and `from_definitions` with `run` reports the
  same estimate and interval as `from_switchback_frame` on the same data.
  Unadjusted means, conversions and ratios are supported under independent,
  shared and fixed-count orders; see the
  [switchback guide](guides/switchback.md#analyze-a-switchback-from-warehouse-definitions).
  Each run captures the three relations, plus `forecasts` when a metric adjusts
  by it, once in TEMP tables; live reads
  refuse with `source.switchback.capture_required`. Floating-point fact
  columns refuse with `source.switchback.float_fact`; cast them to DECIMAL
  or an integer type. Listing a metric in the design's
  `complete_event_metrics` alone makes an absent row count as zero, where
  `from_switchback_frame` also needs `MetricSpec(missing="zero")`.
  Variance-envelope references remain available only on
  `from_switchback_frame`.
  Forecast-adjusted (CUPED) means run when the definitions declare a
  `forecasts` relation and a metric adjusts by it. The relation is copied into
  the same run snapshot as the other relations, and the run reports the same
  estimate and interval as
  `from_switchback_frame(..., pre_assignment_forecasts=...)` on the same
  data; see the
  [forecast-adjusted section](guides/switchback.md#forecast-adjusted-orders-from-the-warehouse).
- [`from_switchback_frame`](guides/switchback.md) accepts unequal exposure
  when the scheduler uniformly draws a fixed number of treated positions
  per cycle. Declare `FixedCountOrder` and the matching arm allocation.
  `increment.power.switchback_profile_plan` sizes an unadjusted mean for
  this schedule, or a conversion under a bounded window-risk model for
  paired or fixed-count schedules. Existing paired mean plans keep their
  moment-t interpretation. Pilot power does not certify coverage: see the
  [fixed-count calendar](reference/switchback-inference.md#unadjusted-means-and-conversions)
  and [paired measurements](reference/switchback-inference.md#coverage-with-few-units-or-blocks).
- `switchback_profile_plan` also sizes several treatment arms from a dataframe pilot, returning one
  grid per arm. Cap refusals carry `cap` and `requested`. Each pair's
  schedule refusal probability is available with `switchback_schedule_refusal_probability(..., arm=...)`.
  See the [several-arm sizing section](guides/switchback.md#size-several-treatment-arms).
- `switchback_profile_plan` refusal codes changed for two-arm inputs: a scalar `effects` refuses with
  `power.switchback.delta` (field `effects`), previously `power.switchback.n`; a non-finite `delta_ref`
  at construction refuses with `power.switchback.delta` (field `delta_ref`), previously
  `model.field.nonfinite`.
- `from_switchback_frame` and the warehouse switchback declaration analyse several treatment
  arms against one control for a fixed-count order with one treated-period count per arm
  (`FixedCountOrder(treated_periods={...})`). Each treatment arm is one comparison against
  control. Each
  primary metric's alpha is divided across its comparisons, one per treatment arm
  (Bonferroni); guardrail and unassigned metrics keep the full alpha. The allocation is
  derived from the per-arm counts when omitted. A written allocation that disagrees with the
  counts refuses with reason `unequal_allocation`. On the warehouse route with a calendar, any design now
  reports a schedule defect before an event-horizon defect. No error code is retired. See the
  [switchback guide](guides/switchback.md#compare-several-treatment-arms). The default
  `UnitCycleTApproximation` is accepted on several arms; a declared variance envelope refuses
  there with `unit_cycle.reference_mismatch` (reason `assignment_or_groups`).
- `increment.power.switchback_schedule_refusal_probability` checks the chance a drawn schedule is refused before outcomes are read. Multi-arm estimates above their work limits refuse before computing, with reason `pair_refusal_too_costly` (an `arm=` pair) or `design_refusal_too_costly` (arm=None); the design refusal's context carries `lower` and `upper` bounds on its probability.

- Switchback readouts can compare ratios of retained totals and adjust a
  mean with a separate, pre-assignment forecast. An undefined rate keeps
  its metric and reason without suppressing other results. To distinguish
  missing responses from missing assignments, pass `SwitchbackObservationSchedule`
  with the full assignment log, roster and cycle count. Without a separate
  log, the dense input requirements are unchanged.
  A missing forecast value affects only the metrics that use it. A scalar
  point with no test retains its reason in live and saved reports; its
  significance is unknown, not false. Fixed-count estimates and pilot tests
  retain small between-block differences even at large integer offsets.
  Ratio and forecast-adjusted guardrails test the unrounded effect against
  the declared threshold. The fixed-count readout flags approximate tests.
  Saved experiments now bind the named outcome column, not its contents.
  Rebuild older switchback experiments that used a different column name
  from the metric: their saved identities cannot tell those columns apart.
  Older saved reports also derive unavailable tests from their recorded
  uncertainty, without changing their saved contents or identity.
  Separate observation logs allocate only retained steps, while still
  checking supplied observations in the discarded window.

- DuckDB accumulates daily ratio statistics more accurately. A sparse day
  with valid data can now report an interval instead of refusing because
  of rounding. Invalid statistics and days without a usable denominator
  are still handled as before.

- `run(..., comparisons=...)` accepts analyst-defined `UnitComparison`
  instances, including `PairwiseComparison` for one-treatment-at-a-time
  statistics, and returns nominal rows on `RunResult.comparisons`. The
  [custom comparisons guide](guides/custom-comparisons.md) covers prepared unit
  slices, unavailable rows, repeated looks, and user-managed multiplicity.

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

- `increment.load_definitions(path)` lists experiments and their declared
  metrics from YAML without connecting to a warehouse or writing a catalog.

- `increment.from_definitions(..., catalog_path=...)` writes the offline
  catalog to a file you choose. Pass the same path to reopen without a
  connection; omitting it preserves the existing location.

- Warehouse result and artifact stores create missing schemas on first write
  in the DuckDB catalog you specify, including an already attached catalog.

- `runnable()` refuses unknown metric names before reading data. It still
  checks eligible metrics you can add from the experiment's definitions.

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

- The optional Python assignment API and locally packed `@increment/assignment`
  use one [v1 protocol](reference/assignment-protocol-v1.md) for enrollment, arms,
  mutually exclusive layers and named holdouts. Neither records exposure nor
  changes analysis of assignments produced by another system.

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

::: increment.estimators.SwitchbackCalendar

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

    `increment.workflows.planning_baseline(experiment, reader, metric)`
    fits a paired mean's moment-t baseline, a fixed-count mean's untreated
    trajectories or a conversion's bounded retained-window risk. Use
    `increment.power.switchback_profile_plan` for the latter two;
    [switchback planning](guides/power-analysis.md#switchback-contrasts)
    explains the model and what counts as an independent replicate.

    `increment.power.switchback_schedule_refusal_probability` checks schedule-only
    refusal risk before a pilot exists; see the [prelaunch check](guides/switchback.md#check-the-schedule-before-launch).

    Multi-arm refusal estimates use work limits; an `arm=` pair above 100,000,000 work units refuses with reason `pair_refusal_too_costly`; an arm=None design above 8,000,000 refuses with `design_refusal_too_costly`, and its context carries `lower` and `upper` bounds on the design refusal probability. Window-schedule designs (`BernoulliWindowOrder`) refuse above 10 treated arms with the same reason and bounds instead. Pair work accounts for precision and draw count. Two-arm refusals have no work limit.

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

::: increment.power.SwitchbackWindowBaseline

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

::: increment.power.switchback_profile_plan

::: increment.power.switchback_schedule_refusal_probability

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

::: increment.results.SwitchbackWindowPowerResult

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

The optional keyword `interactions=` accepts the verified result of
`increment.overlap.prepare_interactions` or `increment.overlap.bind_interaction_scan`.
Omit it to prepare the usual single-experiment dashboard without checking overlap.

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
