"""The hand-written columns and tables of pilot/FEATURES.md."""

# unit -> (what a user does, entry points, guides and reference pages, core pieces it needs,
#          results fixed or random, warehouse path, status)
META: dict[str, tuple[str, str, str, str, str, str, str]] = {
    "plain": (
        "Compares each arm with control on a mean, a ratio or a conversion rate, once, at the end of the experiment.",
        '`from_frame(shape="summary")`, `run`, `render`, `MetricSpec`, `Method`, `View.overall`; `estimators.impute`, `moments_from_summaries`, `to_frame`; `tables.readout_table`, `estimates_to_readout`',
        "guides: quickstart, metric-types, reading-results, refusals, choose-a-method; reference: result-fields, error-codes",
        "none",
        "fixed by inputs",
        "yes (first pilot, DuckDB only)",
        "**Core file** (plan task 33). The first pilot (`pilot/incr/`, `pilot/RESULT.md`) left out: small-count guards and exact conversion inference (unit `conversion-exact`), clusters, missing-value repairs (`impute`), `moments_from_summaries`, more than one covariate (unit `cuped`).",
    ),
    "conversion-exact": (
        "Gets exact intervals, p-values and sample sizes for a conversion or retention rate when counts are small.",
        'the `plain` calls with a conversion or retention metric (`InferenceSpec`); `power.required_sample_size`, `achieved_power`, `minimum_detectable_effect` with `ArmPlanningProcedure.standard("conversion")`; result `BinomialConfidenceSet`',
        "guides: metric-types (Conversion), power-analysis (first example); reference: planning-methods, result-fields",
        "`plain`; `planning` for the sizing half",
        "fixed by inputs (exact counting)",
        "yes, no code of its own: counts come from any reader",
        "Not started. `incr` uses the formulas and names this as left out.",
    ),
    "quantile": (
        "Compares a quantile such as p90 latency between arms.",
        '`MetricSpec(type="quantile")` or YAML `type: quantile`, then `run`; sizing through `power.*` with a quantile baseline',
        "guides: quantile-metrics, metric-types; reference: planning-methods",
        "`plain`; `planning` for sizing",
        "fixed by inputs",
        "yes (per-unit values from definitions or an artifact; saved moments refuse)",
        "Not started.",
    ),
    "segments": (
        "Reads the comparison separately for each value of a segment column.",
        "`from_frame(..., breakouts=[...])`, `View.breakout`, `run(...).readout(view)`; `workflows.breakout_summaries`, `factor_summaries`; results `BreakoutEstimates`",
        "guides: reading-results, experiment-specifications, heterogeneity-and-rollout (first step); reference: result-fields, family-inference",
        "`plain`; `decisions` for the correction across segments",
        "fixed by inputs",
        "yes",
        "**Core file** (plan task 34). The first pilot has one breakdown column, each segment analysed on its own. Missing: correction across segments, exploratory rows, conversion, encouragement and sequential segment rows, `breakout_summaries`.",
    ),
    "days": (
        "Supplies one row per unit per day and reads results day by day, as of each day, over a window after exposure, or as retention.",
        '`from_frame(shape="panel", date=, exposure_date=)`, `View.daily`, `View.asof`, `MetricSpec(type="retention")`, `window_days`; results `DailyMetricValues`, `DailyLiftEstimates`',
        "guides: metric-types (Retention; windows on the panel path), data-model; reference: result-fields",
        "`plain`; `segments` (shares `breakout/estimates.py`); `decisions`",
        "fixed by inputs",
        "yes (`query/_native_day_source.py`, `query/_day_offsets.py`)",
        "**Core file** (plan task 34). The first pilot builds one fixed window per unit in the warehouse; it has no daily or as-of views and no retention bands.",
    ),
    "custom-comparisons": (
        "Plugs in a statistic of their own and lets the package choose the units and outcomes it runs on.",
        "`run(..., comparisons={...})` with `estimators.UnitComparison`, `PairwiseComparison`, `ComparisonResult`, `ComparisonUnavailable`, `ComparisonResults`",
        "guides: custom-comparisons",
        "`plain`; `segments` and `days` for comparisons by segment or by day",
        "fixed by inputs unless the user's statistic draws",
        "yes, where the reader can supply per-unit rows",
        "Not started.",
    ),
    "cuped": (
        "Uses pre-experiment data, or a frozen prediction (CUPAC), to narrow intervals.",
        "`CupedCovariate`, `CupedCovariateBinding`, `MethodSpec`, `Method` with a CUPED adjustment; several or categorical covariates; a prediction column as the covariate",
        "guides: cuped, cupac; reference: variance-reduction",
        "`plain`",
        "fixed by inputs",
        "yes (`query/cuped.py`, `query/_cuped_cells.py`, `query/_cuped_qr.py`), built with `warehouse_reader`",
        "First pilot only: one pre-period covariate. Missing: several and categorical covariates and their inference, saved CUPED evidence, the warehouse routes. Factor absorption becomes a categorical covariate here.",
    ),
    "winsor": (
        "Caps extreme values of a mean metric at a fixed value or a pooled percentile.",
        '`Winsorization`, `MetricSpec(winsorization={"upper_value": ...})` or `{"upper_percentile": ...}`; results `WinsorConfidenceSet`, `BootstrapReference`, `WinsorPermutationTest`',
        "guides: metric-types (Winsorization); reference: variance-reduction, result-fields",
        "`plain`",
        "fixed cap: fixed by inputs; percentile cap: seeded random draws (bootstrap and permutation)",
        "yes",
        "Not started. Fixed upper and lower caps are kept; percentile caps are retired.",
    ),
    "sequential": (
        "Registers a monitoring plan before looking, then decides at each look without inflating false positives; sizes such a plan.",
        "`estimators.SequentialRegistration`, `SequentialModel`, `SequentialCell`, `AlwaysValid`, `AsymptoticMean`, `capture_sequential_snapshot`, `estimate_sequential`, `declare_sequential_freeze`, `snapshot_from_json`, `fit_predeclared_adjustment`; `workflows.capture_sequential`, `sequential_snapshot`; `power.*` with a sequential procedure",
        "guides: sequential-inference, power-analysis; reference: sequential-contracts",
        "`plain`; `decisions`; `planning` for the sizing half",
        "fixed by inputs",
        "yes (`query/sequential_capture.py`)",
        "Not started.",
    ),
    "decisions": (
        "Declares which metrics decide, which are guardrails and how many comparisons are made, and gets adjusted intervals and a verdict.",
        "`AnalysisPlan`, `MultiplicitySpec`, `ExperimentMetric`, margins for guardrails; `RunResult` verdicts; `workflows.compiled_decision_plan`; `estimators.select_exploratory_family`, `exploratory_family_exclusion`; `store.DecisionLog`",
        "guides: multiplicity, metric-types (Margins), reading-results; reference: family-inference",
        "`plain`",
        "fixed by inputs",
        "same on every reader",
        "**Core file** (plan task 33). Not started.",
    ),
    "bayes": (
        "Supplies a prior and reads posterior probabilities beside the usual result.",
        "`run(prior=...)`, `MetricSpec(prior=...)`; `estimators.Normal`, `MixturePrior`, `StudentTPrior`, `RelativeLiftPrior`",
        "guides: priors-and-decisions; reference: bayesian-results",
        "`plain`",
        "fixed by inputs",
        "same on every reader",
        "Not started.",
    ),
    "planning": (
        "Before launch, finds the sample size, the power or the smallest detectable effect.",
        "`power.required_sample_size`, `achieved_power`, `minimum_detectable_effect`, `power_curve`; `Baseline`, `PowerDesign`, `ArmPlanningProcedure`; `workflows.planning_baseline`",
        "guides: power-analysis; reference: planning-methods",
        "`plain`",
        "fixed by inputs",
        "no (takes numbers); `planning_baseline` reads them from any reader",
        "**Core file** (plan task 34). The first pilot (`pilot/incr/planning.py`) has sample size, power and smallest effect by formula for means, ratios and conversion. Missing: exact conversion sizing, quantile, cluster and triggered baselines, sequential and segment-family procedures, power curves, baselines read from data.",
    ),
    "switchback": (
        "Analyses an experiment where treatment switches over time within a store or market, and draws its schedule.",
        "`from_switchback_frame`, `draw_switchback_schedule`, `SwitchbackObservationSchedule`, `View.switchback`, `from_definitions` on a switchback source; `workflows.assignment_diagnostic`; `tables.contrast_results_to_readout`; `estimators.SwitchbackAssignment`, `SwitchbackWindow`, `SwitchbackCalendar`",
        "guides: switchback; reference: switchback-inference",
        "`plain`; `decisions`",
        "fixed by inputs; the schedule draw is a seeded draw",
        "yes (`query/switchback_source.py`), not rewritten",
        "**Written fresh** for analysis (`pilot/incr/switchback/`, `pilot/RESULT-switchback.md`). Missing: the warehouse source (`query/switchback_source.py`, `query/_switchback_calendar.py`), saved files and rendering, health and assignment-integrity columns. Power analysis is unit `switchback-planning`.",
    ),
    "switchback-planning": (
        "Sizes a switchback: power, smallest detectable effect, stores or cycles needed, and the chance a drawn schedule cannot be analysed.",
        "`power.switchback_required_blocks_or_units`, `switchback_achieved_power`, `switchback_minimum_detectable_effect`, `switchback_profile_plan`, `switchback_schedule_refusal_probability`, `unit_cycle_power_lower_bound`; `SwitchbackBaseline` and its variants",
        "guides: switchback, power-analysis; reference: planning-methods, switchback-inference",
        "`plain`; `planning`; `decisions`",
        "closed forms: fixed by inputs; profile and unit-cycle planning: seeded simulation",
        "no",
        "Not started.",
    ),
    "encouragement": (
        "Analyses an experiment that randomises a nudge, not the treatment: effect of the nudge, uptake, and effect on those who took it up.",
        "`Encouragement`, `UptakeSpec`, `ExclusionRestriction` as the design, then `run`",
        "guides: encouragement; reference: causal-methods",
        "`plain`; `decisions` for guardrail and family rows",
        "fixed by inputs",
        "yes",
        "Not started.",
    ),
    "observational": (
        "Compares units that chose their own treatment, adjusting for covariates, and asks how much hidden confounding would overturn the result.",
        "`Observational`, `AdjustmentSet`, `IdentificationGate` as the design, with the IPTW, AIPW or DML method; `estimators.confounding_sensitivity`, `IdentificationError`",
        "guides: observational; reference: causal-methods",
        "`plain`; `decisions` for family rows",
        "fixed by inputs and a seed (cross-fitting splits are seeded draws)",
        "yes (per-unit rows; saved moments refuse)",
        "Not started.",
    ),
    "logged-policy": (
        "Compares two decision policies offline from decisions logged under a fixed policy.",
        "`estimators.estimate_policy_contrast`, `LoggedTrace`, `PolicyRegistry`, `TabularPolicy`",
        "guides: logged-policy; reference: causal-methods",
        "none: stands alone",
        "fixed by inputs",
        "no (dataframes only)",
        "Not started.",
    ),
    "assignment": (
        "Decides which arm a unit gets from its ID and a configuration, and turns results so far into bandit traffic weights.",
        "`assignment.compile_allocation`, `AllocationEvaluator`, `Decision`, `Membership`, `bandit_weights`, `BanditWeights`",
        "guides: assign-experiments, bandit-weights; reference: assignment-protocol-v1",
        "none: stands alone",
        "fixed by inputs (hash draws)",
        "no",
        "Not started.",
    ),
    "heterogeneity": (
        "Asks whether the effect differs across segments, pools segments by meta-analysis and gets a rollout recommendation.",
        "`estimators.segment_heterogeneity`, `segment_contrast`, `segment_rollout_recommendation`; `power.segment_pairwise_required_sample_size`, `segment_pairwise_achieved_power`, `segment_pairwise_minimum_detectable_effect`; `power.joint_q_power_fixed`, `joint_q_power_random` (their code is in `power/core.py`)",
        "guides: heterogeneity-and-rollout",
        "`plain`; `segments`; `decisions`; `planning` for the pairwise sizing",
        "fixed by inputs",
        "works on a segment result from any reader",
        "Not started.",
    ),
    "cate-targeting": (
        "Models how the effect varies with user characteristics, checks the model on held-out units and picks whom to target.",
        "`estimators.estimate_cate`, `validate_cate`, `select_targeting_rule`, `targeting_rule`, `Covariate`, `ClusterBootstrap`",
        "guides: heterogeneity-and-rollout, metric-types (Conditional effects); reference: causal-methods",
        "`plain`",
        "seeded random splits and bootstrap",
        "through any reader that supplies per-unit rows (inferred from `cate.py`, not run on a warehouse)",
        "Not started.",
    ),
    "sitewide": (
        "Scales a measured lift to what the whole site would have gained.",
        "`estimators.sitewide`",
        "guides: sitewide-impact; reference: sitewide-calculation",
        "`plain`",
        "fixed by inputs",
        "yes (site volume from definitions or an artifact)",
        "Not started.",
    ),
    "overlap": (
        "Checks whether two experiments that ran together changed each other's effect, and scans many such pairs.",
        "`overlap.analyze_overlap`, `capture_overlap_frame`, `capture_overlap_warehouse`, `sdk_overlap_plan`, `sdk_overlap_decision`, `simulate_overlap`, `prepare_interactions`, `freeze_interaction_scan`, `capture_interaction_scan`, `analyze_interaction_scan`, `bind_interaction_scan`",
        "guides: overlapping-experiments; reference: overlap-warehouse",
        "`plain`",
        "analysis: fixed by inputs; `simulate_overlap`: seeded simulation",
        "yes (`query/overlap.py`, `query/interaction_history.py`; DuckDB)",
        "Not started.",
    ),
    "srm-health": (
        "Checks that arm counts match the planned split and that the data feeding the experiment look healthy.",
        "`estimators.sample_ratio_mismatch`, `allocation_posterior_bands`; `workflows.srm`, `health_check`, `allocation_history`, `trigger_rates`, `unit_counts`",
        "guides: srm-diagnostics",
        "`plain`",
        "fixed by inputs",
        "yes (counts from any reader)",
        "Not started.",
    ),
    "specification": (
        "Writes the experiment down as one object, checks before reading data whether it can run, and saves it.",
        "`Experiment`, `SourceReference`, `View`, `Experiment.with_views`, `Experiment.to_json`, `Experiment.from_json`, `runnable`, `Runnable`",
        "guides: experiment-specifications, compatibility; reference: capabilities-by-entry-point",
        "`plain`; `decisions`; `days`",
        "fixed by inputs",
        "does not read data",
        "Not started.",
    ),
    "warehouse": (
        "Defines facts, metrics and experiments in YAML and has the package compute them in the warehouse.",
        "`from_definitions`, `load_definitions`, `Definitions`, `Metric`, `ExperimentDefinition`; `query.build_panel_for_metric`, `panel_sql`, `summary_sql`; `workflows.materialize`, `metrics`, `available_metrics`, `experiment_definition`",
        "guides: data-model; reference: warehouse-definitions",
        "`plain`; `segments`; `days`; `decisions`",
        "fixed by inputs",
        "it is the warehouse path",
        "First pilot only (`pilot/incr/warehouse.py`, `pilot/RESULT-warehouse.md`): a per-unit table from an exposure log and event tables, reduced in DuckDB, for the plain path. Missing: YAML definitions and their checks, filters, joins and dimension tables, triggers, clusters, null policies, snapshots, other aggregations, inferring how far data is loaded, runs on BigQuery, Snowflake and Postgres.",
    ),
    "metric-trends": (
        "Charts a defined metric over calendar time with no experiment involved.",
        "`estimators.MetricTrends`, `tables.trend_table`",
        "guides: data-model (one mention); reference: warehouse-definitions",
        "not rebuilt",
        "fixed by inputs",
        "warehouse only",
        "**Left out** (section 3).",
    ),
    "artifacts": (
        "Publishes an experiment's unit-by-day data as a pinned, hashed copy and analyses from that copy later.",
        "`artifacts.publish_unit_day_artifact`, `artifact_context`, `WarehouseArtifactStore`, `UnitDayArtifactRef`, extension requests; `from_unit_day_artifact`; `digest.*`",
        "reference: artifacts-and-replay, saved-formats",
        "`plain`; `days`; `decisions`",
        "fixed by inputs",
        "warehouse only",
        "Not started.",
    ),
    "store": (
        "Saves a run's results and reopens them later, locally or in the warehouse.",
        "`run(..., results_store=...)` with `store.ParquetResultsStore` or `WarehouseResultsStore`; `ResultsStore`, `Run`, `RunHandle`, `HistorySelector`",
        "guides: experiment-specifications (saving); reference: saved-formats",
        "`plain`; `decisions`",
        "fixed by inputs",
        "yes (`store/warehouse.py`), beside the local Parquet store",
        "Not started.",
    ),
    "dashboard": (
        "Opens a four-tab dashboard of one experiment and exports it as HTML or CSV.",
        "`dashboard.prepare_dashboard`, `render_dashboard`, `dashboard_html`, `load_explore`, `render_results`, `render_health`, `readout_csv`, `group_data_csv`, themes",
        "guides: dashboard; reference: dashboard-output",
        "`plain`; `segments`; `days`; `decisions`",
        "fixed by inputs",
        "yes (`query/_native_dashboard.py`)",
        "Not started.",
    ),
    "absorption": (
        "Sharpens an effect by absorbing a factor such as country from a table of per-level summaries.",
        "`estimators.absorb_factor`",
        "reference: variance-reduction (no guide)",
        "not rebuilt as a unit",
        "fixed by inputs",
        "no",
        "**Becomes a categorical covariate** in `cuped` (section 3).",
    ),
    "simulate": (
        "Generates synthetic experiments with a known answer and checks that the package recovers it.",
        "`simulate.Scenario`, `simulate_raw_logs`, `run_end_to_end`, `SwitchbackScenario`, `simulate_switchback_panel`, `run_switchback_end_to_end`, `simulate_logged_run`, `simulate_logged_trace`, `true_policy_value`; `python -m increment.simulate`",
        "guides: logged-policy (to make its data); reference: causal-methods, validation-evidence",
        "not rebuilt as a unit",
        "seeded random draws",
        "no (it writes event logs the warehouse path then reads)",
        "**Becomes test data** beside each unit's known-truth check (section 3).",
    ),
}

SHARED_NOTE = {
    "run engine": (
        "Takes a declared experiment and a reader, works out which results are asked for, calls the estimators and collects rows.",
        "`incr/frame.py` (`analyze`, `estimate`)",
    ),
    "result shapes and frames": (
        "The row and collection types every result comes back in, and their conversion to dataframes.",
        "`incr/estimate.py`, `incr/result.py`",
    ),
    "rendering": (
        "Text, tables and HTML made from result rows, with the caveats printed beside them.",
        "nothing yet",
    ),
    "error catalogue": (
        "Coded errors and the refusals shared by several readers.",
        "`incr/errors.py`",
    ),
    "declarations and validation": (
        "How metrics, designs, methods and plans are declared, and the checks on dataframe input.",
        "`incr/metrics.py`; checks inside `incr/frame.py`",
    ),
    "readers": (
        "The entry calls for the six ways data comes in (unit summary, unit panel, switchback panel, definitions, unit-day artifact, saved moments) and the typed requests a reader answers.",
        "`incr/frame.py` (`summarize`), `incr/warehouse.py`, `incr/moments.py`",
    ),
    "saved formats and identity hashes": (
        "The saved form of a result, the layout of saved moments, canonical JSON and the hashes that identify a unit, a source or a result.",
        "nothing yet",
    ),
    "public facades": ("Modules that only re-export names.", "`incr/__init__.py`"),
}

# unit -> parts (label, files); a name ending in "/" is every file below it, None is the rest.
SPLITS: list[tuple[str, list[tuple[str, list[str] | None]]]] = [
    (
        "warehouse",
        [
            (
                "definitions: YAML loading, binding, fact and dimension resolution",
                [
                    "semantics/loader.py",
                    "semantics/shared.py",
                    "query/fact_resolution.py",
                    "query/dims.py",
                    "query/_relation_resolver.py",
                    "_fact_resolution_refusals.py",
                ],
            ),
            (
                "the panel in SQL: builders, session, the SQL reader",
                [
                    "query/builders.py",
                    "query/session.py",
                    "query/source.py",
                    "query/schemas.py",
                    "query/integrity.py",
                    "query/_timestamps.py",
                    "query/_summary_sql.py",
                    "query/_workflows.py",
                    "query/_float_literals.py",
                    "query/_nonfinite.py",
                    "_warehouse_namespace.py",
                    "_compile_gaps.py",
                    "query/__init__.py",
                ],
            ),
            (
                "the definitions reader",
                [
                    "query/native_source.py",
                    "query/native_contract.py",
                    "query/_native_materialization.py",
                    "query/_native_triggered.py",
                    "query/_native_refusals.py",
                ],
            ),
        ],
    ),
    (
        "switchback",
        [
            ("analysis on dataframes (written fresh)", None),
            (
                "the warehouse source (not yet written)",
                [
                    "query/switchback_source.py",
                    "query/_switchback_calendar.py",
                    "query/ledger.py",
                    "query/_assignment_identity.py",
                ],
            ),
        ],
    ),
    (
        "sequential",
        [
            (
                "registration, state and capture",
                [
                    "sequential_state.py",
                    "sequential_source.py",
                    "semantics/sequential.py",
                    "semantics/rational.py",
                    "_frame_sequential.py",
                    "query/sequential_capture.py",
                    "_source_sequential.py",
                    "_sequential_readouts.py",
                    "readouts/_sequential_scope.py",
                    "readouts/_line3.py",
                    "_predeclared_adjustment.py",
                ],
            ),
            (
                "the tests themselves",
                [
                    "estimation/sequential.py",
                    "estimation/sequential_result.py",
                    "estimation/sequential_runtime.py",
                    "estimation/_sequential_inversion.py",
                    "estimation/_sequential_likelihood.py",
                    "estimation/asymptotic_mean.py",
                    "estimation/asymptotic_joint.py",
                    "estimation/_certified.py",
                ],
            ),
            (
                "sizing",
                [
                    "power/sequential.py",
                    "power/_sequential_certificate.py",
                    "power/_sequential_inverse.py",
                ],
            ),
        ],
    ),
    (
        "overlap",
        [
            (
                "two experiments",
                [
                    "overlap.py",
                    "_frame_overlap.py",
                    "_overlap_evidence.py",
                    "_overlap_moments.py",
                    "_overlap_refusals.py",
                    "_overlap_sdk.py",
                    "semantics/overlap.py",
                    "estimation/overlap.py",
                    "power/overlap.py",
                    "query/overlap.py",
                    "assignment/_archive.py",
                ],
            ),
            (
                "the scan over many pairs",
                [
                    "_interaction_binding.py",
                    "_interaction_capture.py",
                    "_interaction_types.py",
                    "semantics/interaction_scan.py",
                    "semantics/interaction_history.py",
                    "estimation/interaction_scan.py",
                    "query/interaction_history.py",
                    "dashboard/_interaction_html.py",
                ],
            ),
        ],
    ),
    (
        "artifacts",
        [
            (
                "format, extensions and hashes",
                [
                    "semantics/artifact.py",
                    "query/artifact_contract.py",
                    "query/artifact_extensions.py",
                    "query/artifact_digest.py",
                    "query/_artifact_float.py",
                    "_artifact_identity.py",
                    "digest/__init__.py",
                    "artifacts/__init__.py",
                    "artifacts/_query.py",
                    "query/artifact_ports.py",
                ],
            ),
            ("publishing", ["query/artifact_publish.py"]),
            ("reading", ["query/artifact_reader.py"]),
        ],
    ),
    (
        "cuped",
        [
            ("estimators", ["estimation/cuped/"]),
            ("saved evidence", ["_cuped_evidence.py"]),
            ("warehouse routes", ["query/cuped.py", "query/_cuped_cells.py", "query/_cuped_qr.py"]),
        ],
    ),
    (
        "dashboard",
        [
            (
                "preparing the data",
                [
                    "dashboard/_data.py",
                    "_dashboard_capture.py",
                    "query/_native_dashboard.py",
                    "dashboard/_references.py",
                ],
            ),
            (
                "drawing it",
                [
                    "dashboard/_html.py",
                    "dashboard/_app.py",
                    "dashboard/_format.py",
                    "dashboard/_native.py",
                    "dashboard/_theme.py",
                    "dashboard/__init__.py",
                ],
            ),
        ],
    ),
    (
        "switchback-planning",
        [
            (
                "closed forms and schedule checks",
                [
                    "power/switchback.py",
                    "power/switchback_planning.py",
                    "power/switchback_windows.py",
                    "power/switchback_schedule.py",
                    "power/_switchback_guards.py",
                    "power/_planning_rule.py",
                ],
            ),
            (
                "simulation from a pilot",
                ["power/switchback_profiles.py", "power/switchback_profile_search.py"],
            ),
            ("unit-cycle bounds", ["power/unit_cycle.py"]),
        ],
    ),
    (
        "cate-targeting",
        [
            (
                "fitting",
                [
                    "cate.py",
                    "estimation/cate.py",
                    "estimation/_score_design.py",
                    "estimation/_deployment.py",
                ],
            ),
            ("held-out validation and targeting", ["estimation/targeting.py"]),
        ],
    ),
]

# Units that are split or renamed in files:
# (name, what it covers, {unit here: its parts in SPLITS}, plan tasks).
FILE_NAMES = [
    (
        "sbplan",
        "Switchback planning by closed form, the schedule checks and the unit-cycle bounds",
        {"switchback-planning": ["closed forms and schedule checks", "unit-cycle bounds"]},
        "9, then 36",
    ),
    (
        "sbplan_sim",
        "Switchback planning by simulation from a pilot",
        {"switchback-planning": ["simulation from a pilot"]},
        "10, then 36",
    ),
    (
        "sb_warehouse",
        "The warehouse source for switchbacks",
        {"switchback": ["the warehouse source (not yet written)"]},
        "11, then 36",
    ),
    (
        "sequential_sizing",
        "Sizing a sequential plan",
        {"sequential": ["sizing"]},
        "23, then 37",
    ),
    (
        "warehouse_defs",
        "Definitions in YAML, and the panel built in SQL",
        {
            "warehouse": [
                "definitions: YAML loading, binding, fact and dimension resolution",
                "the panel in SQL: builders, session, the SQL reader",
            ]
        },
        "25, then 37",
    ),
    (
        "warehouse_reader",
        "The reader that runs definitions in the warehouse, and the CUPED warehouse routes",
        {"warehouse": ["the definitions reader"], "cuped": ["warehouse routes"]},
        "26, then 37",
    ),
]

# Units built as core files: (unit, plan task, note).
CORE = [
    ("plain", "33", "With clustered units and triggered populations."),
    ("decisions", "33", "Roles, corrections, margins and the verdict."),
    ("segments", "34", "With the correction across segments."),
    (
        "days",
        "34",
        "Daily and as-of rows, windows after exposure, and how retention metrics are built.",
    ),
    (
        "planning",
        "34",
        "Sizing by formula. Exact conversion, quantile, sequential, pairwise and switchback sizing come with their own units.",
    ),
]

# Units that are not rebuilt as units; section 3 says what became of each.
DROPPED = {"metric-trends", "absorption", "simulate"}

# Units that need only the core for their main result: (unit, core pieces beyond `plain`, note).
SIDE_BY_SIDE = [
    (
        "switchback",
        "`decisions`",
        "Analysis is written fresh; it is brought to the finished core and the API page first, with the other switchback units (plan task 36).",
    ),
    ("assignment", "", "Stands alone, with bandit weights."),
    ("logged-policy", "", "Stands alone."),
    ("conversion-exact", "`planning` for the sizing half", ""),
    ("cuped", "", "The estimators and the saved evidence. Takes in factor absorption."),
    ("winsor", "", "Fixed upper and lower caps only."),
    ("bayes", "", ""),
    ("quantile", "`planning` for sizing", ""),
    ("srm-health", "", ""),
    ("encouragement", "`decisions` for guardrail and family rows", ""),
    ("observational", "`decisions` for family rows", ""),
    (
        "sequential",
        "`decisions`",
        "A sequential plan is registered inside the decision plan. Without its sizing.",
    ),
    ("custom-comparisons", "`segments` and `days` for comparisons by segment or by day", ""),
    (
        "heterogeneity",
        "`segments`, `decisions`; `planning` for the pairwise sizing",
        "It works on a segment result.",
    ),
    (
        "warehouse_defs",
        "`days` for the windows",
        "Its SQL reader (`query/source.py`, 2,750 lines) ran only for a published artifact, so that part can wait for `artifacts`.",
    ),
]

# Dependencies that remain between two units outside the core, for a unit's main result:
# (unit, units it needs, core pieces beyond `plain`, what crosses).
NEEDS = [
    (
        "sbplan",
        ["switchback"],
        "`planning`, `decisions`",
        "The assignment laws, the unit-cycle arithmetic, and the rule for when a schedule cannot be analysed.",
    ),
    (
        "sbplan_sim",
        ["switchback", "sbplan"],
        "`planning`, `decisions`",
        "The schedule draw and the test it simulates; from `sbplan`, the planning rule, the guards and the result type.",
    ),
    (
        "sb_warehouse",
        ["switchback", "warehouse_defs"],
        "",
        "The schedule checks and the reduction of events to periods; resolving tables and timestamps from the definitions.",
    ),
    (
        "sequential_sizing",
        ["sequential"],
        "`planning`",
        "The monitoring boundary and the exact arithmetic under it.",
    ),
    (
        "cate-targeting",
        ["observational"],
        "",
        "Covariate encoding, the outcome and propensity models, and the cross-fitting splits.",
    ),
    (
        "warehouse_reader",
        ["warehouse_defs", "cuped"],
        "`segments`, `days`, `decisions`",
        "The loaded definitions and the panel SQL; the CUPED estimators, for the CUPED warehouse routes.",
    ),
    (
        "artifacts",
        ["warehouse_defs", "warehouse_reader"],
        "`days`, `decisions`",
        "It publishes the panel the warehouse path builds, through the same session, schemas and SQL.",
    ),
    (
        "sitewide",
        ["warehouse_defs", "warehouse_reader", "srm-health"],
        "",
        "Site volume is read in the warehouse; a triggered population also needs the sample-ratio test.",
    ),
    (
        "overlap",
        ["assignment", "warehouse_defs", "warehouse_reader"],
        "",
        "It replays allocator decisions. Only the scan over many pairs needs the warehouse units, for its focal experiment.",
    ),
    (
        "specification",
        ["bayes", "sequential", "switchback", "warehouse_defs"],
        "`decisions`, `days`",
        "It checks each unit's options before data is read; today's files import these four for it. A first version needs only the core, and it grows with each unit.",
    ),
    (
        "store",
        ["specification"],
        "`decisions`",
        "A saved run records what was declared and the final decision.",
    ),
    (
        "dashboard",
        ["srm-health"],
        "`segments`, `days`, `decisions`",
        "The health checks, shown beside the core's results. Do it last.",
    ),
]

# Imports between two units outside the core for a combined use, a small helper or a refusal:
# (unit, [(units it reaches into, for what)]).
SMALLER = [
    (
        "cuped",
        [
            (["srm-health"], "the covariate-balance check for several covariates"),
            (["observational"], "the test for a null cell"),
        ],
    ),
    (
        "quantile",
        [
            (["sequential"], "exact bounds on a logarithm, `estimation/_certified.py`"),
            (["heterogeneity", "srm-health"], "a refusal each"),
        ],
    ),
    (
        "encouragement",
        [
            (["cuped"], "adjusted effects"),
            (["sequential"], "monitored effects and uptake"),
            (["conversion-exact"], "routing small counts"),
            (["bayes", "observational", "srm-health"], "refusals"),
        ],
    ),
    (
        "observational",
        [
            (["conversion-exact"], "routing small counts"),
            (["bayes"], "refusing priors it cannot use"),
        ],
    ),
    (
        "heterogeneity",
        [
            (["conversion-exact"], "exact intervals of conversion segments, and refusals"),
            (["sequential"], "a refusal"),
        ],
    ),
    ("cate-targeting", [(["srm-health"], "a refusal")]),
    (
        "sequential",
        [
            (["srm-health"], "the assignment-integrity and covariate-balance checks"),
            (["cuped"], "fitting an adjustment before data arrive"),
            (["artifacts"], "one helper of the warehouse capture"),
        ],
    ),
    (
        "srm-health",
        [
            (["sequential"], "the boundary of the covariate-balance check"),
            (["switchback"], "the assignment laws, to check a switchback's schedule"),
        ],
    ),
    (
        "switchback",
        [
            (["srm-health"], "the assignment-integrity check"),
            (["sbplan", "sbplan_sim"], "planning baselines read from a pilot"),
        ],
    ),
    ("sbplan", [(["sbplan_sim"], "one public call sizes in closed form or by simulation")]),
    (
        "warehouse_defs",
        [
            (["artifacts"], "its session is also the artifact store"),
            (
                ["warehouse_reader", "sequential"],
                "the SQL reader that opens an artifact, and a refusal",
            ),
        ],
    ),
    (
        "warehouse_reader",
        [
            (["artifacts"], "references to published data"),
            (["sequential"], "capturing a look in the warehouse"),
            (["overlap"], "the focal experiment of an interaction scan"),
            (["dashboard"], "the dashboard's group data"),
            (["sb_warehouse"], "the assignment ledger, `query/ledger.py`"),
            (["winsor"], "a refusal"),
        ],
    ),
    (
        "artifacts",
        [
            (["sequential", "cuped"], "the parts of them it stores"),
            (["sb_warehouse"], "the assignment ledger"),
            (["switchback", "winsor"], "a refusal each"),
        ],
    ),
    (
        "overlap",
        [
            (["dashboard"], "the interaction view"),
            (["artifacts"], "one helper for floats in SQL"),
        ],
    ),
    (
        "dashboard",
        [
            (["overlap"], "the interaction view"),
            (["warehouse_reader"], "a refusal"),
        ],
    ),
    ("store", [(["warehouse_defs"], "schema names, for the warehouse store")]),
]

OWNER_ITEMS = [
    ("Comparing arms: means, ratios, conversion", "`plain`; `conversion-exact` for small counts"),
    (
        "Comparing arms: retention metrics",
        "`days` (how they are built), `conversion-exact` (how they are tested)",
    ),
    ("Comparing arms: quantile metrics", "`quantile`"),
    ("Results by segment", "`segments`"),
    ("Results by day", "`days`"),
    ("Custom comparisons", "`custom-comparisons`"),
    ("CUPED and CUPAC", "`cuped`"),
    ("Capping of extreme values", "`winsor` (fixed caps; percentile caps are retired)"),
    ("Sequential monitoring", "`sequential`"),
    ("Adjustment for many metrics or arms", "`decisions`"),
    ("Guardrail metrics", "`decisions`"),
    ("Bayesian summaries and priors", "`bayes`"),
    (
        "Sample size, power, minimum detectable effect",
        "`planning`; `conversion-exact`, `sequential`, `switchback-planning` and `heterogeneity` for their own sizing",
    ),
    ("Switchbacks", "`switchback`, `switchback-planning`"),
    ("Encouragement", "`encouragement`"),
    ("Observational studies", "`observational`"),
    ("Logged-policy evaluation", "`logged-policy`"),
    ("Bandit weights", "`assignment`"),
    (
        "Heterogeneous effects and rollout, with meta-analysis across segments",
        "`heterogeneity`; `cate-targeting` for effects that vary with user characteristics",
    ),
    ("Sitewide impact", "`sitewide`"),
    ("Overlapping experiments", "`overlap`"),
    ("Assignment", "`assignment`"),
    ("Sample-ratio checks", "`srm-health`"),
    ("Experiment specifications", "`specification`"),
    (
        "Dataframes",
        "`plain` (one row per unit, rewritten), `days` (one row per unit per day); the reader files are shared machinery",
    ),
    ("Warehouse definitions", "`warehouse`"),
    (
        "Saved results",
        "`store`; saved input data is `artifacts`; the saved form of a result is shared machinery",
    ),
    ("The dashboard", "`dashboard`"),
]

GUIDES = [
    ("assign-experiments", "`assignment`"),
    ("bandit-weights", "`assignment`"),
    ("choose-a-method", "`plain`: a signpost page that sends the reader to each design's unit"),
    (
        "compatibility",
        "`specification`: a generated table; each row belongs to the unit of its method",
    ),
    ("cupac", "`cuped`"),
    ("cuped", "`cuped`"),
    ("custom-comparisons", "`custom-comparisons`"),
    ("dashboard", "`dashboard`"),
    ("data-model", "`warehouse`; one mention of `metric-trends`, which is left out"),
    ("encouragement", "`encouragement`"),
    ("experiment-specifications", "`specification`; `store` for saving"),
    ("heterogeneity-and-rollout", "`heterogeneity`; `cate-targeting`"),
    ("logged-policy", "`logged-policy`"),
    (
        "metric-types",
        "`plain`; sections for `conversion-exact`, `days`, `quantile`, `winsor`, `decisions`, `cate-targeting`",
    ),
    ("multiplicity", "`decisions`"),
    ("observational", "`observational`"),
    ("overlapping-experiments", "`overlap`"),
    ("power-analysis", "`planning`; `conversion-exact`, `sequential`, `switchback-planning`"),
    ("priors-and-decisions", "`bayes`"),
    ("quantile-metrics", "`quantile`"),
    ("quickstart", "`plain`"),
    ("reading-results", "`plain`; the result shapes and rendering are shared machinery"),
    (
        "refusals",
        "`plain`; the error catalogue is shared machinery and each unit keeps its own refusals",
    ),
    ("sequential-inference", "`sequential`"),
    ("sitewide-impact", "`sitewide`"),
    ("srm-diagnostics", "`srm-health`"),
    ("switchback", "`switchback`; `switchback-planning`"),
]

REFERENCES = [
    ("artifacts-and-replay", "`artifacts`"),
    ("assignment-protocol-v1", "`assignment`"),
    ("bayesian-results", "`bayes`"),
    ("capabilities-by-entry-point", "`specification`: a generated table across units and readers"),
    ("causal-methods", "`observational`; `encouragement`, `cate-targeting`, `logged-policy`"),
    ("dashboard-output", "`dashboard`"),
    ("error-codes", "shared machinery (error catalogue); every unit"),
    ("family-inference", "`decisions`"),
    ("overlap-warehouse", "`overlap`"),
    ("planning-methods", "`planning`"),
    ("release-history", "none: history, not a feature"),
    ("result-fields", "`plain`; shared machinery (result shapes)"),
    ("saved-formats", "`store`, `artifacts`; shared machinery (saved formats)"),
    ("sequential-contracts", "`sequential`"),
    ("sitewide-calculation", "`sitewide`"),
    ("switchback-inference", "`switchback`"),
    ("validation-evidence", "none under `increment/`: it reports the campaigns in `calibration/`"),
    ("variance-reduction", "`cuped`, `winsor`; `absorption`"),
    ("warehouse-definitions", "`warehouse`"),
]

HEAD = [
    "# Today's package, cut into units that can be rewritten one at a time",
    "",
    "Today's package is the {files} Python files under `increment/` at tag `answer-key-2026-12-25`: "
    "**{total} lines**, counted as `wc -l` counts them. Every file is placed in exactly one of three groups: "
    "a **unit** (a feature, or a coherent part of one, that one agent can rewrite), **shared machinery** "
    "(what a rewrite replaces with the core in `pilot/incr/`), or **other**. Paths below are relative to `increment/`.",
    "",
    "Files were placed by following imports from each unit's public calls, then checked by running the guide's examples "
    "under line coverage (`coverage` 7.15) and looking at which function bodies ran. A file with no mark ran in its own unit's run "
    "(a file with no functions counts as run when that run imported it). "
    "**‡** means it ran, but only in a run made for another unit. **†** means no run reached its function bodies: it is placed "
    "from its imports and its name, not from running it.",
    "",
    "The scripts that produce this file are in `pilot/features/_map/`: `assignment.py` is the list that places every file, "
    "`text.py` holds the hand-written columns, and the others count lines and imports, run the examples under coverage and "
    "write the tables. From the repository root, `.venv/bin/python pilot/features/_map/regenerate.py SCRATCH` rewrites this file "
    "and keeps its measurements in the directory `SCRATCH` (it reruns every example, which takes a few minutes), and "
    "`.venv/bin/python pilot/features/_map/verify.py` checks that every file under `increment/` appears below exactly once "
    "with its `wc -l` count and that the totals add up.",
    "",
]

UNITS_INTRO = [
    "## 1. Units",
    "",
    "A unit's own files understate its work where today's code for it lives in files owned elsewhere. "
    "The *shares* column measures that: the lines of other files' function bodies the unit's run executes that the quickstart example does not "
    "(for `plain`, all the lines its run executes in other files).",
    "",
    "*Depends on* marks as **core** the units that are built as core files, so depending on them means importing the core; the other names are units outside it. "
    "*Status* is about the new code, not about the answer key.",
    "",
    "| Unit | What a user does with it | Today's public calls | Guides and reference pages | Its own files, with lines | Files it shares | Depends on | Results | Warehouse path | Status |",
    "|---|---|---|---|---|---|---|---|---|---|",
]

NAMES_INTRO = [
    "**Names in files.** A unit's short name in files is its name here with hyphens as underscores: `srm-health` is `srm_health`. These are split or renamed:",
    "",
    "| Name in files | What it covers | Unit here | Today's lines | Plan tasks |",
    "|---|---|---|---|---|",
]

NO_FILES_OF_THEIR_OWN = [
    "Things on the owner's list that have no files of their own, and where they live:",
    "",
    "- **CUPAC** is the `cuped` unit given a prediction column. No file under `increment/` contains the word; only the guide is specific to it.",
    "- **Guardrail metrics** are a role in the decision plan (`decision.py`, `semantics/models.py`); they belong to `decisions`.",
    "- **Retention metrics** are declared in `semantics/models.py` and `_metric_specs.py`, built in `query/builders.py`, `frame.py` and `_frame_moments.py`, and decided by the conversion route; they belong to `days` for how they are built and to `conversion-exact` for how they are tested.",
    "- **Dataframes** as an input are the reader files in the shared machinery; the first pilot of them is `incr/frame.py`, listed under `plain`. Unit-panel frames are `days`.",
    "- **Clusters** and **triggered populations** are not on the list but cut across many files (`estimation/engine.py`, `power/core.py`, `query/native_source.py`, `query/builders.py`); the only files of their own are `estimation/_adjust/clustered_unadjusted.py` (in `observational`) and `query/_native_triggered.py` (in `warehouse`).",
    "",
]

SHARED_INTRO = [
    "## 2. Shared machinery",
    "",
    "These files belong to no single feature. The plain path already loads most of them: the quickstart example imports "
    "217 files and runs function bodies in 112. A rewrite does not port them; it uses the core. "
    "*Used by* names the units whose own run executes a function body in at least one of the part's files.",
    "",
    "| Part | What it does | Files, with lines | Lines | Used by | In the core today |",
    "|---|---|---|---|---|---|",
]

SHARED_OUTRO = [
    "",
    "Three sets of large files sit in units although almost every run loads them, because their content is one feature's method:",
    "",
    "- `estimation/engine.py` (4,727, in `plain`) is the estimator for the plain path with branches for CUPED, capping, exact conversion, clusters and sequential plans.",
    "- `breakout/estimates.py` (6,247, in `segments`) holds the per-segment and the per-day estimators and their row types; `days` shares it.",
    "- `decision.py`, `plan.py` and `decision_wire.py` (2,808, in `decisions`) compile the decision plan that today's `run` builds for every experiment, even one with a single metric.",
    "",
]

ORDER_INTRO = [
    "## 3. Order of work",
    "",
    "The programme is [REBUILD.md](REBUILD.md) and its tasks are in [REBUILD-PLAN.md](REBUILD-PLAN.md). This section says what the units' dependencies allow inside it.",
    "",
    "**Tried so far.** `plain` is a first pilot (`pilot/incr/`, `pilot/RESULT.md`). It left things out and changed conventions, "
    "so it is to be redone faithfully, as the core (plan tasks 6 and 33). The parts of `planning`, `warehouse`, `segments` and `cuped` "
    "named in the status column belong to that pilot and are redone too. Switchback analysis is written fresh and gives today's results "
    "(`pilot/RESULT-switchback.md`); its power analysis and its warehouse source are still to do (plan tasks 9 to 11 and 36).",
    "",
    "**Can start now, in any order: the answer key for every unit that is rebuilt** (plan tasks 6 to 30). An answer key is today's saved results and the proven method note "
    "([RECIPE.md](RECIPE.md)). The work reads today's package and writes only its own unit's files, so no unit's answer key waits for another's.",
    "",
    "**No unit's code starts before the API page (`pilot/API.md`, plan task 5), the shared comparer (task 31) and the core's design (`pilot/CORE.md`, task 32).** "
    "The core's code comes next, then the other units'. The tables below order them; lines are today's.",
    "",
    "**The core.** These five units are core files. A unit that depends on one of them imports the core:",
    "",
    "| Unit | Lines | Plan task | Note |",
    "|---|---|---|---|",
]

SIDE_BY_SIDE_INTRO = [
    "",
    "**Side by side, once plan task 33 is done and the other core pieces they use exist** (tasks 36 and 37). These units need only the core for their main result:",
    "",
    "| Unit | Lines | Other core pieces | Note |",
    "|---|---|---|---|",
]

NEEDS_INTRO = [
    "",
    "**Dependencies that remain between two units outside the core.** No unit imports another in the rebuild, so the core's design says how each of these crosses. "
    "The code on the left waits for the units it needs:",
    "",
    "| Unit | Lines | Needs | Other core pieces | What crosses |",
    "|---|---|---|---|---|",
]

SMALLER_INTRO = [
    "",
    "**Smaller crossings between the same units.** Today's files also import one another for a combined use, a small helper or a refusal. "
    "None of these holds up a unit's main result; a combination waits for both of its units:",
    "",
    "| Unit | Reaches into |",
    "|---|---|",
]

# Filled with the units outside the core that today's core files import.
CORE_REACHES = (
    "Both tables cover every import between two such units that the import count finds, and `render.py` stops if one is missing. "
    "The opposite direction exists too: today's files of the five core units import {units}. "
    "In the rebuild those attach to the core without it importing them, which is also for the core's design."
)

SPLITS_INTRO = [
    "",
    "**Large units and their parts.** The plan splits `switchback`, `switchback-planning`, `sequential`, `warehouse` and `cuped` as the table of names in files shows:",
    "",
    "| Unit | Lines | Parts |",
    "|---|---|---|",
]

SPLITS_OUTRO = [
    "",
    "`segments` (7,734) is one file of 6,247 lines and does not split by file. The small units can be handed out in groups to one agent: `quantile`, `winsor` and `bayes` are options on one metric (6,021 together); `encouragement` and `observational` share `readouts/_design_scope.py` (10,296 together); `assignment` and `logged-policy` stand alone (2,634 together).",
    "",
    "**What became of the things off the owner's list.** Decided; the plan's scope ledger records it, and [API.md](API.md) shows what a user writes instead:",
    "",
]

# Filled with the measured sizes of the files behind each.
OFF_THE_LIST = [
    "- **The persistent holdout comparison** ({holdout} lines, in *other*) is left out. It was never public: only tests import it. An ordinary comparison on saved memberships does it, and the memberships themselves stay in `assignment`.",
    "- **Metric trends** (`metric-trends`, {trends} lines) are left out: one group-by on the events table does it.",
    "- **Factor absorption** (`absorption`, {absorption} lines) becomes a categorical covariate in `cuped`.",
    "- **`simulate`** ({simulate} lines) becomes test data beside each unit's known-truth check, with no public place.",
    "- **Custom data sources** (`evidence.py`, {evidence} lines, and the request types behind it in the shared readers) become dataframe, warehouse or summary input.",
    "- **Percentile caps** are retired; `winsor` keeps fixed upper and lower caps.",
    "",
    "Thin wrappers are not rewritten either: the facade modules (913 lines), `workflows.py` (42), `results.py` (246) and `estimation/_rank_bands.py` (17, re-exports only).",
    "",
]

LINE_COUNT_NOTE = (
    "`pilot/RESULT.md` gives 248,638 lines for the package. That was 350 files at the commit where it was written; "
    "the tag has {files} files and {total} lines by the same count. The six files under `increment/` that are not Python "
    "(`dashboard/_dashboard.css`, `_shell.html`, `_bridge.js`, `_native.js`, `estimators/manifest.json`, `py.typed`) are not counted."
)
