# Today's package, cut into units that can be rewritten one at a time

Today's package is the 358 Python files under `increment/` at tag `answer-key-2026-12-25`: **252,845 lines**, counted as `wc -l` counts them. Every file is placed in exactly one of three groups: a **unit** (a feature, or a coherent part of one, that one agent can rewrite), **shared machinery** (what a rewrite replaces with the core in `pilot/incr/`), or **other**. Paths below are relative to `increment/`.

Files were placed by following imports from each unit's public calls, then checked by running the guide's examples under line coverage (`coverage` 7.15) and looking at which function bodies ran. A file with no mark ran in its own unit's run (a file with no functions counts as run when that run imported it). **‡** means it ran, but only in a run made for another unit. **†** means no run reached its function bodies: it is placed from its imports and its name, not from running it.

The scripts that produce this file are in `pilot/features/_map/`: `assignment.py` is the list that places every file, `text.py` holds the hand-written columns, and the others count lines and imports, run the examples under coverage and write the tables. From the repository root, `.venv/bin/python pilot/features/_map/regenerate.py SCRATCH` rewrites this file and keeps its measurements in the directory `SCRATCH` (it reruns every example, which takes a few minutes), and `.venv/bin/python pilot/features/_map/verify.py` checks that every file under `increment/` appears below exactly once with its `wc -l` count and that the totals add up.

## 1. Units

A unit's own files understate its work where today's code for it lives in files owned elsewhere. The *shares* column measures that: the lines of other files' function bodies the unit's run executes that the quickstart example does not (for `plain`, all the lines its run executes in other files).

*Depends on* marks as **core** the units that are built as core files, so depending on them means importing the core; the other names are units outside it. *Status* is about the new code, not about the answer key.

| Unit | What a user does with it | Today's public calls | Guides and reference pages | Its own files, with lines | Files it shares | Depends on | Results | Warehouse path | Status |
|---|---|---|---|---|---|---|---|---|---|
| `plain` | Compares each arm with control on a mean, a ratio or a conversion rate, once, at the end of the experiment. | `from_frame(shape="summary")`, `run`, `render`, `MetricSpec`, `Method`, `View.overall`; `estimators.impute`, `moments_from_summaries`, `to_frame`; `tables.readout_table`, `estimates_to_readout` | guides: quickstart, metric-types, reading-results, refusals, choose-a-method; reference: result-fields, error-codes | **10,353** in 9: `estimation/engine.py` 4,727, `estimation/armstats.py` 2,193, `estimation/inference.py` 1,061, `estimation/variance.py` 967, `summaries.py` 463‡, `estimation/_student_t.py` 326, `impute.py` 232, `estimation/_fixed_horizon.py` 192, `estimation/_tails.py` 192 | 8,588 lines in 111 files: `tables.py` 713, `_interpretation.py` 578, `readouts/_randomized_scope.py` 332, `estimation/binomial_rr.py` 313, `breakout/projection.py` 312, `_run.py` 305, and 105 more | none | fixed by inputs | yes (first pilot, DuckDB only) | **Core file** (plan task 33). The first pilot (`pilot/incr/`, `pilot/RESULT.md`) left out: small-count guards and exact conversion inference (unit `conversion-exact`), clusters, missing-value repairs (`impute`), `moments_from_summaries`, more than one covariate (unit `cuped`). |
| `conversion-exact` | Gets exact intervals, p-values and sample sizes for a conversion or retention rate when counts are small. | the `plain` calls with a conversion or retention metric (`InferenceSpec`); `power.required_sample_size`, `achieved_power`, `minimum_detectable_effect` with `ArmPlanningProcedure.standard("conversion")`; result `BinomialConfidenceSet` | guides: metric-types (Conversion), power-analysis (first example); reference: planning-methods, result-fields | **5,126** in 8: `power/_binomial.py` 2,530, `estimation/binomial_rr.py` 1,622, `estimation/conversion_route.py` 456, `estimation/risk_difference.py` 186, `estimation/_binomial_support.py` 167, `estimation/conversion_delta.py` 94†, `_finite_sample_refusals.py` 56†, `_bernoulli_moments.py` 15‡ | 1,172 lines in 27 files: `power/core.py` 651, `estimation/engine.py` 121, `estimation/arm_contract.py` 113, `estimation/results.py` 64, `power/_shared.py` 46, `estimation/armstats.py` 24, and 21 more | **core:** `plain`; `planning` for the sizing half | fixed by inputs (exact counting) | yes, no code of its own: counts come from any reader | Not started. `incr` uses the formulas and names this as left out. |
| `quantile` | Compares a quantile such as p90 latency between arms. | `MetricSpec(type="quantile")` or YAML `type: quantile`, then `run`; sizing through `power.*` with a quantile baseline | guides: quantile-metrics, metric-types; reference: planning-methods | **930** in 1: `estimation/quantile.py` 930 | 395 lines in 32 files: `estimation/_certified.py` 115, `estimation/readout_types.py` 39, `frame.py` 29, `readouts/_metric_rows.py` 28, `readouts/_randomized.py` 21, `readouts/_passes.py` 18, and 26 more | **core:** `plain`; `planning` for sizing | fixed by inputs | yes (per-unit values from definitions or an artifact; saved moments refuse) | Not started. |
| `segments` | Reads the comparison separately for each value of a segment column. | `from_frame(..., breakouts=[...])`, `View.breakout`, `run(...).readout(view)`; `workflows.breakout_summaries`, `factor_summaries`; results `BreakoutEstimates` | guides: reading-results, experiment-specifications, heterogeneity-and-rollout (first step); reference: result-fields, family-inference | **7,734** in 4: `breakout/estimates.py` 6,247, `readouts/_breakout.py` 837, `_breakout_readouts.py` 650, `breakout/__init__.py` 0 | 1,712 lines in 46 files: `frame.py` 427, `readouts/_multiplicity_scope.py` 237, `_frame_validation.py` 129, `result_envelope.py` 119, `_frame_moments.py` 115, `readouts/_evidence.py` 100, and 40 more | **core:** `plain`; `decisions` for the correction across segments | fixed by inputs | yes | **Core file** (plan task 34). The first pilot has one breakdown column, each segment analysed on its own. Missing: correction across segments, exploratory rows, conversion, encouragement and sequential segment rows, `breakout_summaries`. |
| `days` | Supplies one row per unit per day and reads results day by day, as of each day, over a window after exposure, or as retention. | `from_frame(shape="panel", date=, exposure_date=)`, `View.daily`, `View.asof`, `MetricSpec(type="retention")`, `window_days`; results `DailyMetricValues`, `DailyLiftEstimates` | guides: metric-types (Retention; windows on the panel path), data-model; reference: result-fields | **4,951** in 9: `_day_axis.py` 2,417, `_frame_panel.py` 715, `query/_native_day_source.py` 683‡, `readouts/_asof.py` 539‡, `_lift_options.py` 197, `_day_axis_labels.py` 122, `_window.py` 108, `query/_day_offsets.py` 90‡, `readouts/_daily.py` 80 | 2,220 lines in 45 files: `breakout/estimates.py` 627, `frame.py` 401, `_frame_moments.py` 203, `readouts/_line2.py` 179, `readouts/_multiplicity_scope.py` 173, `_frame_validation.py` 128, and 39 more | **core:** `plain`; `segments` (shares `breakout/estimates.py`); `decisions` | fixed by inputs | yes (`query/_native_day_source.py`, `query/_day_offsets.py`) | **Core file** (plan task 34). The first pilot builds one fixed window per unit in the warehouse; it has no daily or as-of views and no retention bands. |
| `custom-comparisons` | Plugs in a statistic of their own and lets the package choose the units and outcomes it runs on. | `run(..., comparisons={...})` with `estimators.UnitComparison`, `PairwiseComparison`, `ComparisonResult`, `ComparisonUnavailable`, `ComparisonResults` | guides: custom-comparisons | **1,112** in 2: `readouts/_comparisons.py` 571, `comparisons.py` 541 | 3,448 lines in 58 files: `frame.py` 546, `breakout/estimates.py` 525, `_day_axis.py` 513, `_frame_moments.py` 298, `readouts/_line2.py` 224, `readouts/_multiplicity_scope.py` 173, and 52 more | **core:** `plain`; `segments` and `days` for comparisons by segment or by day | fixed by inputs unless the user's statistic draws | yes, where the reader can supply per-unit rows | Not started. |
| `cuped` | Uses pre-experiment data, or a frozen prediction (CUPAC), to narrow intervals. | `CupedCovariate`, `CupedCovariateBinding`, `MethodSpec`, `Method` with a CUPED adjustment; several or categorical covariates; a prediction column as the covariate | guides: cuped, cupac; reference: variance-reduction | **9,801** in 14: `query/_cuped_qr.py` 2,679†, `_cuped_evidence.py` 1,303, `estimation/cuped/multicovariate.py` 1,258, `query/_cuped_cells.py` 789‡, `estimation/cuped/scalar.py` 752, `estimation/cuped/types.py` 750, `estimation/cuped/inference.py` 557, `query/cuped.py` 478†, `estimation/cuped/cells.py` 378†, `estimation/cuped/encoding.py` 356, `estimation/cuped/_numeric.py` 267, `estimation/cuped/__init__.py` 110, `estimation/cuped/projections.py` 79, `estimation/cuped/prepare.py` 45 | 8,560 lines in 97 files: `query/native_source.py` 884, `tables.py` 799, `estimation/encouragement.py` 596, `semantics/models.py` 520, `query/builders.py` 480, `estimation/engine.py` 445, and 91 more | **core:** `plain` | fixed by inputs | yes (`query/cuped.py`, `query/_cuped_cells.py`, `query/_cuped_qr.py`), built with `warehouse_reader` | First pilot only: one pre-period covariate. Missing: several and categorical covariates and their inference, saved CUPED evidence, the warehouse routes. Factor absorption becomes a categorical covariate here. |
| `winsor` | Caps extreme values of a mean metric at a fixed value or a pooled percentile. | `Winsorization`, `MetricSpec(winsorization={"upper_value": ...})` or `{"upper_percentile": ...}`; results `WinsorConfidenceSet`, `BootstrapReference`, `WinsorPermutationTest` | guides: metric-types (Winsorization); reference: variance-reduction, result-fields | **3,031** in 8: `estimation/_winsor_bootstrap.py` 960, `winsor.py` 879, `_winsor_rank.py` 495‡, `estimation/winsor.py` 447, `estimation/_winsor_influence.py` 137†, `estimation/_winsor_permutation.py` 58†, `_winsor_errors.py` 38†, `estimation/_rank_bands.py` 17† | 673 lines in 34 files: `estimation/engine.py` 138, `estimation/results.py` 96, `_interpretation.py` 57, `estimation/readout_types.py` 55, `readouts/_metric_rows.py` 53, `frame.py` 36, and 28 more | **core:** `plain` | fixed cap: fixed by inputs; percentile cap: seeded random draws (bootstrap and permutation) | yes | Not started. Fixed upper and lower caps are kept; percentile caps are retired. |
| `sequential` | Registers a monitoring plan before looking, then decides at each look without inflating false positives; sizes such a plan. | `estimators.SequentialRegistration`, `SequentialModel`, `SequentialCell`, `AlwaysValid`, `AsymptoticMean`, `capture_sequential_snapshot`, `estimate_sequential`, `declare_sequential_freeze`, `snapshot_from_json`, `fit_predeclared_adjustment`; `workflows.capture_sequential`, `sequential_snapshot`; `power.*` with a sequential procedure | guides: sequential-inference, power-analysis; reference: sequential-contracts | **13,296** in 22: `sequential_source.py` 1,718, `sequential_state.py` 1,541, `estimation/_sequential_likelihood.py` 1,102, `power/_sequential_inverse.py` 1,043, `power/sequential.py` 954, `power/_sequential_certificate.py` 950, `estimation/_sequential_inversion.py` 862, `estimation/_certified.py` 627, `semantics/sequential.py` 571, `estimation/sequential_result.py` 545, `estimation/asymptotic_joint.py` 522†, `readouts/_sequential_scope.py` 517, `estimation/sequential_runtime.py` 473, `_frame_sequential.py` 445, `estimation/asymptotic_mean.py` 386, `query/sequential_capture.py` 330†, `estimation/sequential.py` 219, `semantics/rational.py` 218, `_sequential_readouts.py` 93, `_predeclared_adjustment.py` 66†, `_source_sequential.py` 66, `readouts/_line3.py` 48† | 3,708 lines in 65 files: `tables.py` 675, `power/core.py` 657, `power/switchback_profiles.py` 346, `_readout_html.py` 273, `_interpretation.py` 184, `power/curve.py` 162, and 59 more | **core:** `plain`; `decisions`; `planning` for the sizing half | fixed by inputs | yes (`query/sequential_capture.py`) | Not started. |
| `decisions` | Declares which metrics decide, which are guardrails and how many comparisons are made, and gets adjusted intervals and a verdict. | `AnalysisPlan`, `MultiplicitySpec`, `ExperimentMetric`, margins for guardrails; `RunResult` verdicts; `workflows.compiled_decision_plan`; `estimators.select_exploratory_family`, `exploratory_family_exclusion`; `store.DecisionLog` | guides: multiplicity, metric-types (Margins), reading-results; reference: family-inference | **6,934** in 17: `decision.py` 1,053, `decision_wire.py` 1,003, `decide/evaluator.py` 822, `readouts/_multiplicity_scope.py` 785, `plan.py` 752, `estimation/family.py` 646, `estimation/exploratory_family.py` 457‡, `estimation/decision_types.py` 366, `store/decision_log.py` 363, `_exploratory.py` 134, `_multiplicity.py` 103, `estimation/multiplicity.py` 100, `_plan_compatibility.py` 94, `_policy_alpha.py` 93, `estimation/_fcr_reinterval.py` 87, `decide/__init__.py` 56†, `decide/family.py` 20† | 5,306 lines in 66 files: `tables.py` 716, `sources.py` 493, `sequential_source.py` 397, `estimation/binomial_rr.py` 309, `estimation/results.py` 307, `sequential_state.py` 304, and 60 more | **core:** `plain` | fixed by inputs | same on every reader | **Core file** (plan task 33). Not started. |
| `bayes` | Supplies a prior and reads posterior probabilities beside the usual result. | `run(prior=...)`, `MetricSpec(prior=...)`; `estimators.Normal`, `MixturePrior`, `StudentTPrior`, `RelativeLiftPrior` | guides: priors-and-decisions; reference: bayesian-results | **2,060** in 4: `estimation/_relative_posterior.py` 916†, `estimation/priors.py` 540, `estimation/_relative_conjugate.py` 439, `_posterior_projection.py` 165 | 243 lines in 24 files: `estimation/inference.py` 81, `estimation/results.py` 43, `semantics/models.py` 17, `decision.py` 16, `readouts/_randomized_scope.py` 14, `estimation/readout_types.py` 12, and 18 more | **core:** `plain` | fixed by inputs | same on every reader | Not started. |
| `planning` | Before launch, finds the sample size, the power or the smallest detectable effect. | `power.required_sample_size`, `achieved_power`, `minimum_detectable_effect`, `power_curve`; `Baseline`, `PowerDesign`, `ArmPlanningProcedure`; `workflows.planning_baseline` | guides: power-analysis; reference: planning-methods | **7,446** in 8: `power/core.py` 5,227, `power/_noncentral_t.py` 752, `_planning_baseline.py` 597, `power/curve.py` 450, `power/_shared.py` 147, `power/__init__.py` 118, `power/_search.py` 97, `power/_validation.py` 58 | 2,760 lines in 60 files: `power/switchback_profiles.py` 346, `power/_sequential_certificate.py` 331, `estimation/quantile.py` 309, `power/sequential.py` 309, `power/_sequential_inverse.py` 287, `estimation/armstats.py` 142, and 54 more | **core:** `plain` | fixed by inputs | no (takes numbers); `planning_baseline` reads them from any reader | **Core file** (plan task 34). The first pilot (`pilot/incr/planning.py`) has sample size, power and smallest effect by formula for means, ratios and conversion. Missing: exact conversion sizing, quantile, cluster and triggered baselines, sequential and segment-family procedures, power curves, baselines read from data. |
| `switchback` | Analyses an experiment where treatment switches over time within a store or market, and draws its schedule. | `from_switchback_frame`, `draw_switchback_schedule`, `SwitchbackObservationSchedule`, `View.switchback`, `from_definitions` on a switchback source; `workflows.assignment_diagnostic`; `tables.contrast_results_to_readout`; `estimators.SwitchbackAssignment`, `SwitchbackWindow`, `SwitchbackCalendar` | guides: switchback; reference: switchback-inference | **15,363** in 26: `switchback.py` 3,790, `estimation/contrast.py` 1,802, `estimation/contrast_results.py` 1,592, `query/switchback_source.py` 1,571, `semantics/assignment.py` 755, `_frame_switchback_observations.py` 615, `_unit_cycle.py` 547, `_frame_switchback_calendar.py` 523, `estimation/switchback_windows.py` 454, `_switchback_draw.py` 386, `_frame_switchback_metrics.py` 342, `_switchback_metric_admission.py` 327, `query/ledger.py` 327†, `_assignment_ledger_contract.py` 314, `_study.py` 301, `readouts/_contrast_scope.py` 283, `estimation/switchback_metrics.py` 267, `_switchback_refusals.py` 266, `semantics/unit_cycle.py` 245, `_frame_switchback_schedule.py` 218, `query/_switchback_calendar.py` 124, `query/_assignment_identity.py` 109†, `_switchback_procedures.py` 84, `_frame_ledger.py` 83, `_unit_cycle_references.py` 27, `_switchback_small_design.py` 11 | 4,036 lines in 57 files: `power/switchback_profiles.py` 537, `semantics/models.py` 495, `power/switchback.py` 318, `power/switchback_profile_search.py` 262, `power/switchback_windows.py` 254, `builders.py` 212, and 51 more | **core:** `plain`; `decisions`; **units:** `warehouse_defs` | fixed by inputs; the schedule draw is a seeded draw | yes (`query/switchback_source.py`), not rewritten | **Written fresh** for analysis (`pilot/incr/switchback/`, `pilot/RESULT-switchback.md`). Missing: the warehouse source (`query/switchback_source.py`, `query/_switchback_calendar.py`), saved files and rendering, health and assignment-integrity columns. Power analysis is unit `switchback-planning`. |
| `switchback-planning` | Sizes a switchback: power, smallest detectable effect, stores or cycles needed, and the chance a drawn schedule cannot be analysed. | `power.switchback_required_blocks_or_units`, `switchback_achieved_power`, `switchback_minimum_detectable_effect`, `switchback_profile_plan`, `switchback_schedule_refusal_probability`, `unit_cycle_power_lower_bound`; `SwitchbackBaseline` and its variants | guides: switchback, power-analysis; reference: planning-methods, switchback-inference | **9,174** in 9: `power/unit_cycle.py` 3,045†, `power/switchback_profiles.py` 1,756, `power/switchback.py` 1,457, `power/switchback_windows.py` 1,192, `power/switchback_profile_search.py` 634, `power/switchback_schedule.py` 434, `power/switchback_planning.py` 313, `power/_planning_rule.py` 174, `power/_switchback_guards.py` 169 | 7,010 lines in 72 files: `switchback.py` 1,354, `estimation/contrast.py` 678, `query/switchback_source.py` 636, `semantics/models.py` 495, `estimation/contrast_results.py` 438, `builders.py` 212, and 66 more | **core:** `plain`; `planning`; `decisions`; **units:** `switchback` | closed forms: fixed by inputs; profile and unit-cycle planning: seeded simulation | no | Not started. |
| `encouragement` | Analyses an experiment that randomises a nudge, not the treatment: effect of the nudge, uptake, and effect on those who took it up. | `Encouragement`, `UptakeSpec`, `ExclusionRestriction` as the design, then `run` | guides: encouragement; reference: causal-methods | **2,683** in 2: `estimation/encouragement.py` 2,024, `readouts/_encouragement.py` 659 | 789 lines in 33 files: `readouts/_design_scope.py` 291, `readouts/_run.py` 103, `estimation/armstats.py` 97, `_evidence_types.py` 49, `decide/evaluator.py` 35, `frame.py` 23, and 27 more | **core:** `plain`; `decisions` for guardrail and family rows | fixed by inputs | yes | Not started. |
| `observational` | Compares units that chose their own treatment, adjusting for covariates, and asks how much hidden confounding would overturn the result. | `Observational`, `AdjustmentSet`, `IdentificationGate` as the design, with the IPTW, AIPW or DML method; `estimators.confounding_sensitivity`, `IdentificationError` | guides: observational; reference: causal-methods | **7,613** in 15: `estimation/_adjust/common.py` 1,614, `estimation/adjust.py` 1,255, `estimation/_adjust/overlap.py` 1,124, `readouts/_observational.py` 566, `estimation/_adjust/clustered_unadjusted.py` 500†, `estimation/_adjust/encoding.py` 456, `estimation/crossfit.py` 416, `estimation/_adjust/iptw.py` 415, `estimation/confounding.py` 346‡, `estimation/_adjust/dml.py` 329, `estimation/_adjust/aipw.py` 261‡, `estimation/_adjust/learners.py` 207, `estimation/_adjust/value_scale.py` 87, `estimation/_adjust/weight_diagnostics.py` 36, `estimation/_adjust/__init__.py` 1 | 2,186 lines in 48 files: `tables.py` 686, `readouts/_design_scope.py` 259, `_readout_html.py` 256, `estimation/results.py` 224, `_interpretation.py` 184, `readouts/_run.py` 84, and 42 more | **core:** `plain`; `decisions` for family rows | fixed by inputs and a seed (cross-fitting splits are seeded draws) | yes (per-unit rows; saved moments refuse) | Not started. |
| `logged-policy` | Compares two decision policies offline from decisions logged under a fixed policy. | `estimators.estimate_policy_contrast`, `LoggedTrace`, `PolicyRegistry`, `TabularPolicy` | guides: logged-policy; reference: causal-methods | **1,576** in 5: `logged_policy/trace.py` 594, `logged_policy/estimator.py` 404, `logged_policy/policy.py` 310, `logged_policy/_refusals.py` 227†, `logged_policy/__init__.py` 41 | 65 lines in 1 files: `simulate/bandit_loggers.py` 65 | none: stands alone | fixed by inputs | no (dataframes only) | Not started. |
| `assignment` | Decides which arm a unit gets from its ID and a configuration, and turns results so far into bandit traffic weights. | `assignment.compile_allocation`, `AllocationEvaluator`, `Decision`, `Membership`, `bandit_weights`, `BanditWeights` | guides: assign-experiments, bandit-weights; reference: assignment-protocol-v1 | **1,058** in 7: `assignment/_bandit.py` 300, `assignment/_config.py` 276, `estimation/_bandit_weights.py` 244, `assignment/_evaluate.py` 141, `assignment/_types.py` 44, `assignment/_hash.py` 39, `assignment/__init__.py` 14 | 19 lines in 1 files: `errors.py` 19 | none: stands alone | fixed by inputs (hash draws) | no | Not started. |
| `heterogeneity` | Asks whether the effect differs across segments, pools segments by meta-analysis and gets a rollout recommendation. | `estimators.segment_heterogeneity`, `segment_contrast`, `segment_rollout_recommendation`; `power.segment_pairwise_required_sample_size`, `segment_pairwise_achieved_power`, `segment_pairwise_minimum_detectable_effect`; `power.joint_q_power_fixed`, `joint_q_power_random` (their code is in `power/core.py`) | guides: heterogeneity-and-rollout | **3,802** in 5: `breakout/heterogeneity.py` 1,257, `estimation/meta.py` 995, `power/pairwise.py` 884†, `breakout/rollout.py` 426, `estimation/rollout.py` 240 | 2,871 lines in 50 files: `breakout/estimates.py` 738, `frame.py` 427, `_breakout_readouts.py` 238, `readouts/_multiplicity_scope.py` 237, `readouts/_breakout.py` 181, `_frame_validation.py` 129, and 44 more | **core:** `plain`; `segments`; `decisions`; `planning` for the pairwise sizing | fixed by inputs | works on a segment result from any reader | Not started. |
| `cate-targeting` | Models how the effect varies with user characteristics, checks the model on held-out units and picks whom to target. | `estimators.estimate_cate`, `validate_cate`, `select_targeting_rule`, `targeting_rule`, `Covariate`, `ClusterBootstrap` | guides: heterogeneity-and-rollout, metric-types (Conditional effects); reference: causal-methods | **7,160** in 5: `estimation/targeting.py` 4,355, `estimation/cate.py` 1,533, `cate.py` 1,025, `estimation/_deployment.py` 159, `estimation/_score_design.py` 88† | 186 lines in 26 files: `frame.py` 32, `_frame_moments.py` 23, `_frame_validation.py` 17, `decision.py` 16, `_canonical.py` 12, `decide/evaluator.py` 12, and 20 more | **core:** `plain`; **units:** `observational` | seeded random splits and bootstrap | through any reader that supplies per-unit rows (inferred from `cate.py`, not run on a warehouse) | Not started. |
| `sitewide` | Scales a measured lift to what the whole site would have gained. | `estimators.sitewide` | guides: sitewide-impact; reference: sitewide-calculation | **1,852** in 2: `estimation/sitewide.py` 1,381, `_sitewide.py` 471 | 6,571 lines in 51 files: `query/native_source.py` 935, `query/artifact_publish.py` 573, `query/session.py` 572, `query/builders.py` 556, `query/artifact_contract.py` 527, `query/artifact_reader.py` 467, and 45 more | **core:** `plain`; **units:** `warehouse_defs`, `warehouse_reader`, `srm-health` | fixed by inputs | yes (site volume from definitions or an artifact) | Not started. |
| `overlap` | Checks whether two experiments that ran together changed each other's effect, and scans many such pairs. | `overlap.analyze_overlap`, `capture_overlap_frame`, `capture_overlap_warehouse`, `sdk_overlap_plan`, `sdk_overlap_decision`, `simulate_overlap`, `prepare_interactions`, `freeze_interaction_scan`, `capture_interaction_scan`, `analyze_interaction_scan`, `bind_interaction_scan` | guides: overlapping-experiments; reference: overlap-warehouse | **12,479** in 19: `semantics/interaction_scan.py` 1,984, `query/overlap.py` 1,742, `query/interaction_history.py` 1,438, `semantics/interaction_history.py` 1,094, `estimation/overlap.py` 724, `dashboard/_interaction_html.py` 674, `estimation/interaction_scan.py` 662, `_overlap_evidence.py` 639, `semantics/overlap.py` 608, `_frame_overlap.py` 570, `power/overlap.py` 536, `_interaction_binding.py` 439, `_interaction_types.py` 278, `_overlap_sdk.py` 274, `overlap.py` 249, `_interaction_capture.py` 216, `assignment/_archive.py` 157, `_overlap_moments.py` 137, `_overlap_refusals.py` 58 | 11,855 lines in 105 files: `query/native_source.py` 1,363, `dashboard/_html.py` 1,287, `tables.py` 817, `dashboard/_app.py` 664, `_day_axis.py` 659, `breakout/estimates.py` 655, and 99 more | **core:** `plain`; **units:** `assignment`, `warehouse_defs`, `warehouse_reader` | analysis: fixed by inputs; `simulate_overlap`: seeded simulation | yes (`query/overlap.py`, `query/interaction_history.py`; DuckDB) | Not started. |
| `srm-health` | Checks that arm counts match the planned split and that the data feeding the experiment look healthy. | `estimators.sample_ratio_mismatch`, `allocation_posterior_bands`; `workflows.srm`, `health_check`, `allocation_history`, `trigger_rates`, `unit_counts` | guides: srm-diagnostics | **2,600** in 7: `estimation/diagnostics.py` 877, `_health.py` 540, `estimation/assignment_integrity.py` 385, `_source_diagnostics.py` 359, `estimation/health.py` 235, `readouts/_srm.py` 173, `_trigger_integrity.py` 31† | 135 lines in 15 files: `readouts/_evidence.py` 29, `frame.py` 23, `_frame_moments.py` 18, `decision.py` 16, `sources.py` 15, `query/artifact_contract.py` 8, and 9 more | **core:** `plain` | fixed by inputs | yes (counts from any reader) | Not started. |
| `specification` | Writes the experiment down as one object, checks before reading data whether it can run, and saves it. | `Experiment`, `SourceReference`, `View`, `Experiment.with_views`, `Experiment.to_json`, `Experiment.from_json`, `runnable`, `Runnable` | guides: experiment-specifications, compatibility; reference: capabilities-by-entry-point | **2,186** in 4: `_runnability.py` 891, `kernel/experiment.py` 611, `kernel/resolver.py` 561, `kernel/schema.py` 123† | 5,885 lines in 67 files: `breakout/estimates.py` 1,116, `_day_axis.py` 581, `frame.py` 532, `result_envelope.py` 507, `readouts/_line2.py` 269, `readouts/_multiplicity_scope.py` 256, and 61 more | **core:** `plain`; `decisions`; `days`; **units:** `bayes`, `sequential`, `switchback`, `warehouse_defs` | fixed by inputs | does not read data | Not started. |
| `warehouse` | Defines facts, metrics and experiments in YAML and has the package compute them in the warehouse. | `from_definitions`, `load_definitions`, `Definitions`, `Metric`, `ExperimentDefinition`; `query.build_panel_for_metric`, `panel_sql`, `summary_sql`; `workflows.materialize`, `metrics`, `available_metrics`, `experiment_definition` | guides: data-model; reference: warehouse-definitions | **19,550** in 24: `query/native_source.py` 6,827, `query/builders.py` 3,192, `query/source.py` 2,750‡, `query/session.py` 2,509, `semantics/loader.py` 1,070, `query/fact_resolution.py` 534, `query/schemas.py` 396, `semantics/shared.py` 346‡, `query/_native_materialization.py` 266, `query/_native_triggered.py` 227‡, `query/integrity.py` 191, `query/native_contract.py` 190, `query/dims.py` 185‡, `query/_native_refusals.py` 142‡, `query/_workflows.py` 127‡, `_warehouse_namespace.py` 126‡, `query/_summary_sql.py` 126‡, `_compile_gaps.py` 122, `query/_timestamps.py` 116, `query/_relation_resolver.py` 45‡, `query/__init__.py` 18, `query/_float_literals.py` 18†, `_fact_resolution_refusals.py` 14, `query/_nonfinite.py` 13† | 5,356 lines in 83 files: `breakout/estimates.py` 771, `frame.py` 396, `semantics/models.py` 370, `estimation/binomial_rr.py` 312, `readouts/_multiplicity_scope.py` 243, `builders.py` 225, and 77 more | **core:** `plain`; `segments`; `days`; `decisions`; **units:** `cuped` | fixed by inputs | it is the warehouse path | First pilot only (`pilot/incr/warehouse.py`, `pilot/RESULT-warehouse.md`): a per-unit table from an exposure log and event tables, reduced in DuckDB, for the plain path. Missing: YAML definitions and their checks, filters, joins and dimension tables, triggers, clusters, null policies, snapshots, other aggregations, inferring how far data is loaded, runs on BigQuery, Snowflake and Postgres. |
| `metric-trends` | Charts a defined metric over calendar time with no experiment involved. | `estimators.MetricTrends`, `tables.trend_table` | guides: data-model (one mention); reference: warehouse-definitions | **1,649** in 2: `reporting.py` 954, `query/calendar.py` 695 | 975 lines in 12 files: `semantics/models.py` 502, `semantics/loader.py` 202, `query/builders.py` 79, `query/fact_resolution.py` 73, `query/session.py` 40, `query/_timestamps.py` 27, and 6 more | not rebuilt | fixed by inputs | warehouse only | **Left out** (section 3). |
| `artifacts` | Publishes an experiment's unit-by-day data as a pinned, hashed copy and analyses from that copy later. | `artifacts.publish_unit_day_artifact`, `artifact_context`, `WarehouseArtifactStore`, `UnitDayArtifactRef`, extension requests; `from_unit_day_artifact`; `digest.*` | reference: artifacts-and-replay, saved-formats | **12,247** in 12: `query/artifact_reader.py` 3,156‡, `query/artifact_extensions.py` 1,919, `query/artifact_digest.py` 1,721, `semantics/artifact.py` 1,591‡, `query/artifact_contract.py` 1,590, `query/artifact_publish.py` 1,544‡, `artifacts/__init__.py` 273‡, `query/_artifact_float.py` 143, `query/artifact_ports.py` 127, `digest/__init__.py` 119†, `_artifact_identity.py` 37‡, `artifacts/_query.py` 27 | 5,211 lines in 74 files: `query/native_source.py` 904, `query/builders.py` 433, `sequential_source.py` 425, `semantics/models.py` 356, `frame.py` 321, `sequential_state.py` 307, and 68 more | **core:** `plain`; `days`; `decisions`; **units:** `warehouse_defs`, `warehouse_reader` | fixed by inputs | warehouse only | Not started. |
| `store` | Saves a run's results and reopens them later, locally or in the warehouse. | `run(..., results_store=...)` with `store.ParquetResultsStore` or `WarehouseResultsStore`; `ResultsStore`, `Run`, `RunHandle`, `HistorySelector` | guides: experiment-specifications (saving); reference: saved-formats | **1,212** in 5: `store/types.py` 537, `store/warehouse.py` 328†, `store/parquet.py` 298, `store/__init__.py` 31, `store/base.py` 18 | 6,140 lines in 68 files: `breakout/estimates.py` 1,116, `_day_axis.py` 581, `frame.py` 532, `result_envelope.py` 507, `readouts/_line2.py` 269, `readouts/_multiplicity_scope.py` 256, and 62 more | **core:** `plain`; `decisions`; **units:** `specification` | fixed by inputs | yes (`store/warehouse.py`), beside the local Parquet store | Not started. |
| `dashboard` | Opens a four-tab dashboard of one experiment and exports it as HTML or CSV. | `dashboard.prepare_dashboard`, `render_dashboard`, `dashboard_html`, `load_explore`, `render_results`, `render_health`, `readout_csv`, `group_data_csv`, themes | guides: dashboard; reference: dashboard-output | **9,793** in 10: `dashboard/_html.py` 3,987, `dashboard/_data.py` 2,032, `dashboard/_app.py` 1,571, `dashboard/_format.py` 543, `dashboard/_native.py` 408, `dashboard/_references.py` 369, `dashboard/_theme.py` 304, `_dashboard_capture.py` 256, `query/_native_dashboard.py` 247, `dashboard/__init__.py` 76 | 7,026 lines in 78 files: `query/native_source.py` 1,162, `tables.py` 792, `_day_axis.py` 645, `breakout/estimates.py` 600, `query/builders.py` 508, `semantics/models.py` 340, and 72 more | **core:** `plain`; `segments`; `days`; `decisions`; **units:** `srm-health` | fixed by inputs | yes (`query/_native_dashboard.py`) | Not started. |
| `absorption` | Sharpens an effect by absorbing a factor such as country from a table of per-level summaries. | `estimators.absorb_factor` | reference: variance-reduction (no guide) | **629** in 2: `estimation/absorption.py` 410, `absorption.py` 219 | 10 lines in 1 files: `estimation/armstats.py` 10 | not rebuilt as a unit | fixed by inputs | no | **Becomes a categorical covariate** in `cuped` (section 3). |
| `simulate` | Generates synthetic experiments with a known answer and checks that the package recovers it. | `simulate.Scenario`, `simulate_raw_logs`, `run_end_to_end`, `SwitchbackScenario`, `simulate_switchback_panel`, `run_switchback_end_to_end`, `simulate_logged_run`, `simulate_logged_trace`, `true_policy_value`; `python -m increment.simulate` | guides: logged-policy (to make its data); reference: causal-methods, validation-evidence | **6,293** in 7: `simulate/cluster_dgp.py` 2,446†, `simulate/runner.py` 1,478, `simulate/dgp.py` 1,354, `simulate/_cluster_reconstruction.py` 593†, `simulate/bandit_loggers.py` 368‡, `simulate/__init__.py` 42, `simulate/__main__.py` 12† | 465 lines in 11 files: `query/builders.py` 277, `semantics/models.py` 50, `logged_policy/policy.py` 35, `query/_day_offsets.py` 30, `query/_timestamps.py` 27, `estimation/engine.py` 26, and 5 more | not rebuilt as a unit | seeded random draws | no (it writes event logs the warehouse path then reads) | **Becomes test data** beside each unit's known-truth check (section 3). |

The 31 units hold 191,693 lines in 274 files. Of those lines, 161,756 are in files that ran in their own unit's run, 15,181 in files marked ‡ and 14,756 in files marked †.

**Names in files.** A unit's short name in files is its name here with hyphens as underscores: `srm-health` is `srm_health`. These are split or renamed:

| Name in files | What it covers | Unit here | Today's lines | Plan tasks |
|---|---|---|---|---|
| `sbplan` | Switchback planning by closed form, the schedule checks and the unit-cycle bounds | `switchback-planning` | 6,784 | 9, then 36 |
| `sbplan_sim` | Switchback planning by simulation from a pilot | `switchback-planning` | 2,390 | 10, then 36 |
| `sb_warehouse` | The warehouse source for switchbacks | `switchback` | 2,131 | 11, then 36 |
| `sequential_sizing` | Sizing a sequential plan | `sequential` | 2,947 | 23, then 37 |
| `warehouse_defs` | Definitions in YAML, and the panel built in SQL | `warehouse` | 11,898 | 25, then 37 |
| `warehouse_reader` | The reader that runs definitions in the warehouse, and the CUPED warehouse routes | `warehouse`, `cuped` | 11,598 | 26, then 37 |

`switchback` (13,232 lines), `sequential` (10,349 lines) and `cuped` (5,855 lines) keep their names for the rest; no file is named for `switchback-planning` or `warehouse`.

Things on the owner's list that have no files of their own, and where they live:

- **CUPAC** is the `cuped` unit given a prediction column. No file under `increment/` contains the word; only the guide is specific to it.
- **Guardrail metrics** are a role in the decision plan (`decision.py`, `semantics/models.py`); they belong to `decisions`.
- **Retention metrics** are declared in `semantics/models.py` and `_metric_specs.py`, built in `query/builders.py`, `frame.py` and `_frame_moments.py`, and decided by the conversion route; they belong to `days` for how they are built and to `conversion-exact` for how they are tested.
- **Dataframes** as an input are the reader files in the shared machinery; the first pilot of them is `incr/frame.py`, listed under `plain`. Unit-panel frames are `days`.
- **Clusters** and **triggered populations** are not on the list but cut across many files (`estimation/engine.py`, `power/core.py`, `query/native_source.py`, `query/builders.py`); the only files of their own are `estimation/_adjust/clustered_unadjusted.py` (in `observational`) and `query/_native_triggered.py` (in `warehouse`).

## 2. Shared machinery

These files belong to no single feature. The plain path already loads most of them: the quickstart example imports 217 files and runs function bodies in 112. A rewrite does not port them; it uses the core. *Used by* names the units whose own run executes a function body in at least one of the part's files.

| Part | What it does | Files, with lines | Lines | Used by | In the core today |
|---|---|---|---|---|---|
| run engine | Takes a declared experiment and a reader, works out which results are asked for, calls the estimators and collects rows. | `readouts/_evidence.py` 2,226, `_run.py` 1,372, `readouts/_metric_rows.py` 962, `readouts/_design_scope.py` 900, `_execute.py` 873, `_analysis_config.py` 868, `readouts/_run.py` 798, `kernel/contracts.py` 795, `readouts/_passes.py` 772, `readouts/_randomized.py` 698, `readouts/_randomized_scope.py` 688, `readouts/_line2.py` 597, `readouts/_whole_window.py` 596, `_readout_request.py` 550, `readouts/_common.py` 375, `kernel/context.py` 317, `readouts/_run_acquisition.py` 281, `_evidence_dispatch.py` 271, `estimators/registry.py` 236, `readouts/_provider.py` 177, `readouts/_requests.py` 140, `kernel/ports.py` 137, `readouts/_source_digest.py` 101, `_run_spines.py` 58, `readouts/_metric_type.py` 47, `readouts/_execution_context.py` 43, `readouts/__init__.py` 30, `kernel/__init__.py` 12 | 14,920 in 28 | 26 of 31 units; all but `logged-policy`, `assignment`, `metric-trends`, `absorption`, `simulate` | `incr/frame.py` (`analyze`, `estimate`) |
| result shapes and frames | The row and collection types every result comes back in, and their conversion to dataframes. | `estimation/results.py` 4,588, `estimation/readout_types.py` 1,864, `breakout/projection.py` 809, `results.py` 246, `estimation/advisory.py` 49, `_labels.py` 44, `estimation/_result_types.py` 22 | 7,622 in 7 | 27 of 31 units; all but `logged-policy`, `assignment`, `metric-trends`, `absorption` | `incr/estimate.py`, `incr/result.py` |
| rendering | Text, tables and HTML made from result rows, with the caveats printed beside them. | `tables.py` 2,705, `_interpretation.py` 2,233, `_readout_html.py` 605, `_display.py` 256 | 5,799 in 4 | 24 of 31 units; all but `logged-policy`, `assignment`, `sitewide`, `srm-health`, `metric-trends`, `absorption`, `simulate` | nothing yet |
| error catalogue | Coded errors and the refusals shared by several readers. | `errors.py` 1,204, `_evidence_refusals.py` 931, `estimation/_readout_refusals.py` 263, `kernel/program_refusals.py` 75, `_assignment_refusals.py` 49 | 2,522 in 5 | all 31 units | `incr/errors.py` |
| declarations and validation | How metrics, designs, methods and plans are declared, and the checks on dataframe input. | `semantics/models.py` 4,640, `_frame_validation.py` 2,739, `estimation/arm_contract.py` 957, `declarations.py` 812, `_metric_specs.py` 496, `semantics/design.py` 377, `compatibility.py` 374, `semantics/__init__.py` 66, `_optional.py` 57, `_literals.py` 48, `_immutable.py` 36 | 10,602 in 11 | 29 of 31 units; all but `assignment`, `absorption` | `incr/metrics.py`; checks inside `incr/frame.py` |
| readers | The entry calls for the six ways data comes in (unit summary, unit panel, switchback panel, definitions, unit-day artifact, saved moments) and the typed requests a reader answers. | `frame.py` 3,039, `sources.py` 2,894, `_frame_moments.py` 2,160, `_evidence_types.py` 1,172, `builders.py` 1,122, `_binding.py` 580, `_evidence_scopes.py` 543, `_source_types.py` 520, `_evidence_loaders.py` 469, `_source_operations.py` 371, `_source_workflows.py` 370, `evidence.py` 220, `_source_identity.py` 68, `_source_admission.py` 59, `workflows.py` 42 | 13,629 in 15 | 29 of 31 units; all but `assignment`, `absorption` | `incr/frame.py` (`summarize`), `incr/warehouse.py`, `incr/moments.py` |
| saved formats and identity hashes | The saved form of a result, the layout of saved moments, canonical JSON and the hashes that identify a unit, a source or a result. | `result_envelope.py` 2,147, `_moment_plan.py` 297, `_canonical.py` 295, `_identity.py` 68 | 2,807 in 4 | all 31 units | nothing yet |
| public facades | Modules that only re-export names. | `estimators/__init__.py` 494, `estimation/__init__.py` 232, `__init__.py` 187 | 913 in 3 | 29 of 31 units; all but `assignment`, `simulate` | `incr/__init__.py` |

Shared machinery is 58,814 lines in 77 files. The first pilot of the core that replaces it is 1,551 lines in 9 files (`pilot/incr/*.py`, counted the same way; the switchback package beside it is 3,433 more).

Three sets of large files sit in units although almost every run loads them, because their content is one feature's method:

- `estimation/engine.py` (4,727, in `plain`) is the estimator for the plain path with branches for CUPED, capping, exact conversion, clusters and sequential plans.
- `breakout/estimates.py` (6,247, in `segments`) holds the per-segment and the per-day estimators and their row types; `days` shares it.
- `decision.py`, `plan.py` and `decision_wire.py` (2,808, in `decisions`) compile the decision plan that today's `run` builds for every experiment, even one with a single metric.

## 3. Order of work

The programme is [REBUILD.md](REBUILD.md) and its tasks are in [REBUILD-PLAN.md](REBUILD-PLAN.md). This section says what the units' dependencies allow inside it.

**Tried so far.** `plain` is a first pilot (`pilot/incr/`, `pilot/RESULT.md`). It left things out and changed conventions, so it is to be redone faithfully, as the core (plan tasks 6 and 33). The parts of `planning`, `warehouse`, `segments` and `cuped` named in the status column belong to that pilot and are redone too. Switchback analysis is written fresh and gives today's results (`pilot/RESULT-switchback.md`); its power analysis and its warehouse source are still to do (plan tasks 9 to 11 and 36).

**Can start now, in any order: the answer key for every unit that is rebuilt** (plan tasks 6 to 30). An answer key is today's saved results and the proven method note ([RECIPE.md](RECIPE.md)). The work reads today's package and writes only its own unit's files, so no unit's answer key waits for another's.

**No unit's code starts before the API page (`pilot/API.md`, plan task 5), the shared comparer (task 31) and the core's design (`pilot/CORE.md`, task 32).** The core's code comes next, then the other units'. The tables below order them; lines are today's.

**The core.** These five units are core files. A unit that depends on one of them imports the core:

| Unit | Lines | Plan task | Note |
|---|---|---|---|
| `plain` | 10,353 | 33 | With clustered units and triggered populations. |
| `decisions` | 6,934 | 33 | Roles, corrections, margins and the verdict. |
| `segments` | 7,734 | 34 | With the correction across segments. |
| `days` | 4,951 | 34 | Daily and as-of rows, windows after exposure, and how retention metrics are built. |
| `planning` | 7,446 | 34 | Sizing by formula. Exact conversion, quantile, sequential, pairwise and switchback sizing come with their own units. |

**Side by side, once plan task 33 is done and the other core pieces they use exist** (tasks 36 and 37). These units need only the core for their main result:

| Unit | Lines | Other core pieces | Note |
|---|---|---|---|
| `switchback` | 13,232 | `decisions` | Analysis is written fresh; it is brought to the finished core and the API page first, with the other switchback units (plan task 36). |
| `assignment` | 1,058 |  | Stands alone, with bandit weights. |
| `logged-policy` | 1,576 |  | Stands alone. |
| `conversion-exact` | 5,126 | `planning` for the sizing half |  |
| `cuped` | 5,855 |  | The estimators and the saved evidence. Takes in factor absorption. |
| `winsor` | 3,031 |  | Fixed upper and lower caps only. |
| `bayes` | 2,060 |  |  |
| `quantile` | 930 | `planning` for sizing |  |
| `srm-health` | 2,600 |  |  |
| `encouragement` | 2,683 | `decisions` for guardrail and family rows |  |
| `observational` | 7,613 | `decisions` for family rows |  |
| `sequential` | 10,349 | `decisions` | A sequential plan is registered inside the decision plan. Without its sizing. |
| `custom-comparisons` | 1,112 | `segments` and `days` for comparisons by segment or by day |  |
| `heterogeneity` | 3,802 | `segments`, `decisions`; `planning` for the pairwise sizing | It works on a segment result. |
| `warehouse_defs` | 11,898 | `days` for the windows | Its SQL reader (`query/source.py`, 2,750 lines) ran only for a published artifact and is not rebuilt; the core's own query reads the events. |

**Dependencies that remain between two units outside the core.** No unit imports another in the rebuild, so the core's design says how each of these crosses. The code on the left waits for the units it needs:

| Unit | Lines | Needs | Other core pieces | What crosses |
|---|---|---|---|---|
| `sbplan` | 6,784 | `switchback` | `planning`, `decisions` | The assignment laws, the unit-cycle arithmetic, and the rule for when a schedule cannot be analysed. |
| `sbplan_sim` | 2,390 | `switchback`, `sbplan` | `planning`, `decisions` | The schedule draw and the test it simulates; from `sbplan`, the planning rule, the guards and the result type. |
| `sb_warehouse` | 2,131 | `switchback`, `warehouse_defs` |  | The schedule checks and the reduction of events to periods; resolving tables and timestamps from the definitions. |
| `sequential_sizing` | 2,947 | `sequential` | `planning` | The monitoring boundary and the exact arithmetic under it. |
| `cate-targeting` | 7,160 | `observational` |  | Covariate encoding, the outcome and propensity models, and the cross-fitting splits. |
| `warehouse_reader` | 11,598 | `warehouse_defs`, `cuped` | `segments`, `days`, `decisions` | The loaded definitions and the panel SQL; the CUPED estimators, for the CUPED warehouse routes. |
| `artifacts` | 12,247 | `warehouse_defs`, `warehouse_reader` | `days`, `decisions` | It publishes the panel the warehouse path builds, through the same session, schemas and SQL. |
| `sitewide` | 1,852 | `warehouse_defs`, `warehouse_reader`, `srm-health` |  | Site volume is read in the warehouse; a triggered population also needs the sample-ratio test. |
| `overlap` | 12,479 | `assignment`, `warehouse_defs`, `warehouse_reader` |  | It replays allocator decisions. Only the scan over many pairs needs the warehouse units, for its focal experiment. |
| `specification` | 2,186 | `bayes`, `sequential`, `switchback`, `warehouse_defs` | `decisions`, `days` | It checks each unit's options before data is read; today's files import these four for it. A first version needs only the core, and it grows with each unit. |
| `store` | 1,212 | `specification` | `decisions` | A saved run records what was declared and the final decision. |
| `dashboard` | 9,793 | `srm-health` | `segments`, `days`, `decisions` | The health checks, shown beside the core's results. Do it last. |

**Smaller crossings between the same units.** Today's files also import one another for a combined use, a small helper or a refusal. None of these holds up a unit's main result; a combination waits for both of its units:

| Unit | Reaches into |
|---|---|
| `cuped` | `srm-health` (the covariate-balance check for several covariates); `observational` (the test for a null cell) |
| `quantile` | `sequential` (exact bounds on a logarithm, `estimation/_certified.py`); `heterogeneity`, `srm-health` (a refusal each) |
| `encouragement` | `cuped` (adjusted effects); `sequential` (monitored effects and uptake); `conversion-exact` (routing small counts); `bayes`, `observational`, `srm-health` (refusals) |
| `observational` | `conversion-exact` (routing small counts); `bayes` (refusing priors it cannot use) |
| `heterogeneity` | `conversion-exact` (exact intervals of conversion segments, and refusals); `sequential` (a refusal) |
| `cate-targeting` | `srm-health` (a refusal) |
| `sequential` | `srm-health` (the assignment-integrity and covariate-balance checks); `cuped` (fitting an adjustment before data arrive); `artifacts` (one helper of the warehouse capture) |
| `srm-health` | `sequential` (the boundary of the covariate-balance check); `switchback` (the assignment laws, to check a switchback's schedule) |
| `switchback` | `srm-health` (the assignment-integrity check); `sbplan`, `sbplan_sim` (planning baselines read from a pilot) |
| `sbplan` | `sbplan_sim` (one public call sizes in closed form or by simulation) |
| `warehouse_defs` | `artifacts` (its session is also the artifact store); `warehouse_reader`, `sequential` (the SQL reader that opens an artifact, and a refusal) |
| `warehouse_reader` | `artifacts` (references to published data); `sequential` (capturing a look in the warehouse); `overlap` (the focal experiment of an interaction scan); `dashboard` (the dashboard's group data); `sb_warehouse` (the assignment ledger, `query/ledger.py`); `winsor` (a refusal) |
| `artifacts` | `sequential`, `cuped` (the parts of them it stores); `sb_warehouse` (the assignment ledger); `switchback`, `winsor` (a refusal each) |
| `overlap` | `dashboard` (the interaction view); `artifacts` (one helper for floats in SQL) |
| `dashboard` | `overlap` (the interaction view); `warehouse_reader` (a refusal) |
| `store` | `warehouse_defs` (schema names, for the warehouse store) |

Both tables cover every import between two such units that the import count finds, and `render.py` stops if one is missing. The opposite direction exists too: today's files of the five core units import `bayes`, `conversion-exact`, `cuped`, `encouragement`, `heterogeneity`, `observational`, `quantile`, `sbplan`, `sbplan_sim`, `sequential`, `sequential_sizing`, `srm-health`, `store`, `switchback`, `warehouse_defs`, `warehouse_reader`, `winsor`. In the rebuild those attach to the core without it importing them, which is also for the core's design.

**Large units and their parts.** The plan splits `switchback`, `switchback-planning`, `sequential`, `warehouse` and `cuped` as the table of names in files shows:

| Unit | Lines | Parts |
|---|---|---|
| `warehouse` | 19,550 | definitions: YAML loading, binding, fact and dimension resolution 2,194; the panel in SQL: builders, session, the SQL reader 9,704; the definitions reader 7,652 |
| `switchback` | 15,363 | analysis on dataframes (written fresh) 13,232; the warehouse source (not yet written) 2,131 |
| `sequential` | 13,296 | registration, state and capture 5,613; the tests themselves 4,736; sizing 2,947 |
| `overlap` | 12,479 | two experiments 5,694; the scan over many pairs 6,785 |
| `artifacts` | 12,247 | format, extensions and hashes 7,547; publishing 1,544; reading 3,156 |
| `cuped` | 9,801 | estimators 4,552; saved evidence 1,303; warehouse routes 3,946 |
| `dashboard` | 9,793 | preparing the data 2,904; drawing it 6,889 |
| `switchback-planning` | 9,174 | closed forms and schedule checks 3,739; simulation from a pilot 2,390; unit-cycle bounds 3,045 |
| `cate-targeting` | 7,160 | fitting 2,805; held-out validation and targeting 4,355 |

`segments` (7,734) is one file of 6,247 lines and does not split by file. The small units can be handed out in groups to one agent: `quantile`, `winsor` and `bayes` are options on one metric (6,021 together); `encouragement` and `observational` share `readouts/_design_scope.py` (10,296 together); `assignment` and `logged-policy` stand alone (2,634 together).

**What became of the things off the owner's list.** Decided; the plan's scope ledger records it, and [API.md](API.md) shows what a user writes instead:

- **The persistent holdout comparison** (2,131 lines, in *other*) is left out. It was never public: only tests import it. An ordinary comparison on saved memberships does it, and the memberships themselves stay in `assignment`.
- **Metric trends** (`metric-trends`, 1,649 lines) are left out: one group-by on the events table does it.
- **Factor absorption** (`absorption`, 629 lines) becomes a categorical covariate in `cuped`.
- **`simulate`** (6,293 lines) becomes test data beside each unit's known-truth check, with no public place.
- **Custom data sources** (`evidence.py`, 220 lines, and the request types behind it in the shared readers) become dataframe, warehouse or summary input.
- **Percentile caps** are retired; `winsor` keeps fixed upper and lower caps.
- **Artifacts** (`artifacts`, 12,247 lines) are retired: a pinned copy is a table the user saves and analyses later.
- **The switchback variance envelope** (`switchback-planning`, unit-cycle bounds, 3,045 lines) and **sizing a switchback by simulation** (2,390) are retired; the t formula sizes what the simulation did.

Thin wrappers are not rewritten either: the facade modules (913 lines), `workflows.py` (42), `results.py` (246) and `estimation/_rank_bands.py` (17, re-exports only).

## 4. Totals

| Group | Files | Lines |
|---|---|---|
| Units (31) | 274 | 191,693 |
| Shared machinery (8 parts) | 77 | 58,814 |
| Other (3 named below) | 7 | 2,338 |
| **Sum** | **358** | **252,845** |
| Package, counted by `count.py` | 358 | 252,845 |

Other:

| Name | Files, with lines | Lines |
|---|---|---|
| persistent holdout comparison (not exported; reached only from tests) | `_holdout_records.py` 976, `_holdout_roster.py` 510, `_holdout_exposure.py` 419, `power/holdout.py` 164, `_holdout_look.py` 62 | 2,131 |
| documentation tooling (compatibility page generator support) | `_compatibility_inspector.py` 204 | 204 |
| empty namespace | `experimental/__init__.py` 3 | 3 |

Units, largest first:

| Unit | Files | Lines |
|---|---|---|
| `warehouse` | 24 | 19,550 |
| `switchback` | 26 | 15,363 |
| `sequential` | 22 | 13,296 |
| `overlap` | 19 | 12,479 |
| `artifacts` | 12 | 12,247 |
| `plain` | 9 | 10,353 |
| `cuped` | 14 | 9,801 |
| `dashboard` | 10 | 9,793 |
| `switchback-planning` | 9 | 9,174 |
| `segments` | 4 | 7,734 |
| `observational` | 15 | 7,613 |
| `planning` | 8 | 7,446 |
| `cate-targeting` | 5 | 7,160 |
| `decisions` | 17 | 6,934 |
| `simulate` | 7 | 6,293 |
| `conversion-exact` | 8 | 5,126 |
| `days` | 9 | 4,951 |
| `heterogeneity` | 5 | 3,802 |
| `winsor` | 8 | 3,031 |
| `encouragement` | 2 | 2,683 |
| `srm-health` | 7 | 2,600 |
| `specification` | 4 | 2,186 |
| `bayes` | 4 | 2,060 |
| `sitewide` | 2 | 1,852 |
| `metric-trends` | 2 | 1,649 |
| `logged-policy` | 5 | 1,576 |
| `store` | 5 | 1,212 |
| `custom-comparisons` | 2 | 1,112 |
| `assignment` | 7 | 1,058 |
| `quantile` | 1 | 930 |
| `absorption` | 2 | 629 |
| **all units** | **274** | **191,693** |

`pilot/RESULT.md` gives 248,638 lines for the package. That was 350 files at the commit where it was written; the tag has 358 files and 252,845 lines by the same count. The six files under `increment/` that are not Python (`dashboard/_dashboard.css`, `_shell.html`, `_bridge.js`, `_native.js`, `estimators/manifest.json`, `py.typed`) are not counted.

## Where each item on the owner's list lands

| Owner's item | Unit |
|---|---|
| Comparing arms: means, ratios, conversion | `plain`; `conversion-exact` for small counts |
| Comparing arms: retention metrics | `days` (how they are built), `conversion-exact` (how they are tested) |
| Comparing arms: quantile metrics | `quantile` |
| Results by segment | `segments` |
| Results by day | `days` |
| Custom comparisons | `custom-comparisons` |
| CUPED and CUPAC | `cuped` |
| Capping of extreme values | `winsor` (fixed caps; percentile caps are retired) |
| Sequential monitoring | `sequential` |
| Adjustment for many metrics or arms | `decisions` |
| Guardrail metrics | `decisions` |
| Bayesian summaries and priors | `bayes` |
| Sample size, power, minimum detectable effect | `planning`; `conversion-exact`, `sequential`, `switchback-planning` and `heterogeneity` for their own sizing |
| Switchbacks | `switchback`, `switchback-planning` |
| Encouragement | `encouragement` |
| Observational studies | `observational` |
| Logged-policy evaluation | `logged-policy` |
| Bandit weights | `assignment` |
| Heterogeneous effects and rollout, with meta-analysis across segments | `heterogeneity`; `cate-targeting` for effects that vary with user characteristics |
| Sitewide impact | `sitewide` |
| Overlapping experiments | `overlap` |
| Assignment | `assignment` |
| Sample-ratio checks | `srm-health` |
| Experiment specifications | `specification` |
| Dataframes | `plain` (one row per unit, rewritten), `days` (one row per unit per day); the reader files are shared machinery |
| Warehouse definitions | `warehouse` |
| Saved results | `store`; saved input data is `artifacts`; the saved form of a result is shared machinery |
| The dashboard | `dashboard` |

## Where each guide and reference page lands

| Guide (`docs/guides/`) | Unit | Run under coverage |
|---|---|---|
| assign-experiments | `assignment` | no Python example; ran `examples/assignment/server.py`, which its shell block runs; files that ran: 4 of 11 imported |
| bandit-weights | `assignment` | first example (line 30): files that ran: 7; all examples (4 of 4 ran): 7 |
| choose-a-method | `plain`: a signpost page that sends the reader to each design's unit | no code on the page; not run |
| compatibility | `specification`: a generated table; each row belongs to the unit of its method | no code on the page; not run |
| cupac | `cuped` | first example (line 112): files that ran: 112; all examples (1 of 1 ran): 112 |
| cuped | `cuped` | first example (line 19): files that ran: 110; all examples (1 of 1 ran): 110 |
| custom-comparisons | `custom-comparisons` | first example (line 18): files that ran: 2; all examples (8 of 8 ran): 115 |
| dashboard | `dashboard` | first example (line 33): files that ran: 123; all examples (2 of 2 ran): 132 |
| data-model | `warehouse`; one mention of `metric-trends`, which is left out | first example (line 10): files that ran: 116; all examples (2 of 2 ran): 126 |
| encouragement | `encouragement` | first example (line 25): files that ran: 105; all examples (1 of 1 ran): 105 |
| experiment-specifications | `specification`; `store` for saving | first example (line 12): files that ran: 109; all examples (5 of 5 ran): 121 |
| heterogeneity-and-rollout | `heterogeneity`; `cate-targeting` | first example (line 14): files that ran: 107; all examples (2 of 2 ran): 109 |
| logged-policy | `logged-policy` | first example (line 20): files that ran: 20; all examples (1 of 1 ran): 20 |
| metric-types | `plain`; sections for `conversion-exact`, `days`, `quantile`, `winsor`, `decisions`, `cate-targeting` | first example (line 19): files that ran: 109; all examples (4 of 5 ran): 111 (1 marked skip on the page) |
| multiplicity | `decisions` | first example (line 31): files that ran: 114; all examples (2 of 2 ran): 123 |
| observational | `observational` | first example (line 21): files that ran: 110; all examples (1 of 1 ran): 110 |
| overlapping-experiments | `overlap` | no Python example; ran `examples/overlap.py` and `examples/overlap_power.py`, which its shell blocks run; files that ran: 52 of 207 imported |
| power-analysis | `planning`; `conversion-exact`, `sequential`, `switchback-planning` | first example (line 14, marked skip on the page, run with the skip lifted): files that ran: 32; all examples (8 of 8 ran): 86 |
| priors-and-decisions | `bayes` | first example (line 15): files that ran: 109; all examples (2 of 2 ran): 109 |
| quantile-metrics | `quantile` | first example (line 10): files that ran: 107; all examples (1 of 1 ran): 107 |
| quickstart | `plain` | first example (line 20): files that ran: 110; all examples (2 of 2 ran): 112 |
| reading-results | `plain`; the result shapes and rendering are shared machinery | first example (line 12): files that ran: 110; all examples (3 of 3 ran): 115 |
| refusals | `plain`; the error catalogue is shared machinery and each unit keeps its own refusals | first example (line 14): files that ran: 1; all examples (2 of 2 ran): 106 |
| sequential-inference | `sequential` | first example (line 40): files that ran: 111; all examples (2 of 2 ran): 112 |
| sitewide-impact | `sitewide` | no Python example; ran the six examples of `reference/sitewide-calculation.md`; files that ran: 85 of 205 imported |
| srm-diagnostics | `srm-health` | first example (line 38): files that ran: 71; all examples (3 of 3 ran): 73 |
| switchback | `switchback`; `switchback-planning` | first example (line 48): files that ran: 27; all examples (33 of 33 ran): 125 |

| Reference page (`docs/reference/`) | Unit |
|---|---|
| artifacts-and-replay | `artifacts` |
| assignment-protocol-v1 | `assignment` |
| bayesian-results | `bayes` |
| capabilities-by-entry-point | `specification`: a generated table across units and readers |
| causal-methods | `observational`; `encouragement`, `cate-targeting`, `logged-policy` |
| dashboard-output | `dashboard` |
| error-codes | shared machinery (error catalogue); every unit |
| family-inference | `decisions` |
| overlap-warehouse | `overlap` |
| planning-methods | `planning` |
| release-history | none: history, not a feature |
| result-fields | `plain`; shared machinery (result shapes) |
| saved-formats | `store`, `artifacts`; shared machinery (saved formats) |
| sequential-contracts | `sequential` |
| sitewide-calculation | `sitewide` |
| switchback-inference | `switchback` |
| validation-evidence | none under `increment/`: it reports the campaigns in `calibration/` |
| variance-reduction | `cuped`, `winsor`; `absorption` |
| warehouse-definitions | `warehouse` |

