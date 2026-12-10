# Parity matrix coverage

Counts and trackers only. Every per-ingress outcome, reason and authority lives in
`tests/parity_harness/matrix.py` (`RULES`, `_SPECS`); `tests/test_parity_matrix.py` runs
the cheapest cell with a running ingress per supported (metric, method, design-feature)
capability, plus one cell per recorded preflight-refusal hazard, on pull requests.
Asymptotic-retention variants use the cheapest running cell per code path.
`INCREMENT_PARITY_MATRIX=full` also generates all remaining cells and variants, marked
`exhaustive`.

Every count below is generated from `matrix.iter_cells()` and `matrix.classify()`.

## Axes

| Axis | Values |
|---|---|
| metric | 14: mean, conversion, ratio, retention, quantile, total, active, windowed_mean, windowed_conversion, windowed_ratio, windowed_retention, windowed_quantile, windowed_total, windowed_active |
| view | run, breakout, daily, asof |
| option | none, cuped, winsor_fixed, winsor_percentile, cluster, sequential, observational, ni_margin |
| day_boundary | utc, fixed_offset |
| missing | error, zero, skip, impute |

Cells: 3,584. Ingress-cells (6 constructors each): 21,504.

## Cells per disposition

| Status | Cells |
|---|---|
| supported | 550 |
| source_limited | 512 |
| construction_limited | 1,288 |
| not_expressible | 960 |
| unfinished | 274 |
| unsound | 0 |
| total | 3,584 |

## Ingress verdicts per status

Verdicts are per leg: 5,376 legs carry 32,256 ingress verdicts.

| Ingress | supported | source_limited | construction_limited | not_expressible | unfinished | unsound |
|---|---|---|---|---|---|---|
| from_definitions | 704 | 0 | 476 | 3,976 | 220 | 0 |
| from_unit_day_artifact | 700 | 0 | 472 | 3,976 | 228 | 0 |
| from_unit_summary | 102 | 1,536 | 1,544 | 1,824 | 370 | 0 |
| from_unit_panel | 508 | 920 | 1,912 | 1,632 | 404 | 0 |
| from_switchback_panel | 8 | 1,684 | 1,476 | 1,920 | 288 | 0 |
| from_moments | 144 | 1,598 | 1,612 | 1,728 | 294 | 0 |

## Cells where one ingress runs and another does not

Cells with a mixed run/refusal verdict across ingresses: 546.

## Unfinished cells and trackers

Each tracker is a kata issue linked to t8tc; each cell below carries the code now raised.

| Tracker | Cells | Code now raised, per ingress | What is unfinished |
|---|---|---|---|
| `0f6d` | 64 | definitions: breakout.quantile; unit_day_artifact: query.builders.asof_group_summary_metric_type_not_implemented, readout.metric.quantile_grain, readout.observational.quantile; unit_panel: frame.asof.quantile_unsupported, readout.metric.quantile_grain | the same quantile x day-axis hazard raises the breakout code here, not the catalog's readout.metric.quantile_grain |
| `1cr4` | 48 | definitions: sequential.route.unsupported; unit_day_artifact: sequential.route.unsupported; unit_panel: sequential.route.unsupported; unit_summary: sequential.source.invalid | every observation window must be bounded by the common registered reveal window |
| `66mg` | 36 | definitions: arm.metric.quantile_cluster, arm.metric.quantile_cuped; moments: frame.metric.cuped_does_apply; switchback_panel: frame.metric.cuped_does_apply; unit_day_artifact: arm.metric.quantile_cluster, artifact.extension.invalid; unit_panel: frame.metric.cuped_does_apply; unit_summary: frame.metric.cuped_does_apply, source.frame.cluster_capability | a quantile has no mean to adjust |
| `6z2f` | 160 | moments: frame.metric.window_days_supported; switchback_panel: frame.metric.window_days_supported; unit_day_artifact: frame.metric.window_days_supported; unit_panel: frame.metric.window_days_supported; unit_summary: frame.metric.window_days_supported | the artifact route reads a windowed quantile through the frame declaration and refuses it, while the definitions route that published it runs |
| `r3bg` | 10 | definitions: readout.metric.quantile_alternative; moments: readout.metric.quantile_alternative; unit_day_artifact: readout.metric.quantile_alternative; unit_panel: readout.metric.quantile_alternative; unit_summary: readout.metric.quantile_alternative | a one-sided alternative (a non-inferiority margin) is not supported for quantile metrics yet |

A hazard that several routes refuse with different codes is unfinished on every route that raises it (`matrix._reconcile_hazards`); `check_disposition` rejects a diverging hazard with no tracker. Tracker `66mg` covers both quantile x CUPED (`arm.metric.quantile_cuped`, `frame.metric.cuped_does_apply`, `artifact.extension.invalid`) and quantile x cluster (`arm.metric.quantile_cluster`, `source.frame.cluster_capability`); `0f6d` and `1cr4` cover the quantile day-axis and unbounded-sequential hazards the same way.


An observational design has no quantile estimator. The readout seam (`increment/estimation/_readout_refusals.py::refuse_observational_quantile`) refuses `run()` with `readout.observational.quantile` on the definitions, artifact, unit-summary, unit-panel and portable (`from_moments`) ingresses. A windowed quantile reaches the seam on the warehouse routes only; the frame routes refuse its window declaration first (`6z2f`). Descriptive day-axis value legs do not call `validate_readout_adjustment`; the artifact's unwindowed `run_asof()` value leg raises `readout.observational.quantile` from its source guard and remains under `0f6d` with the other quantile x day-axis ordering discrepancies.

### Portable quantile cells

A quantile has no moments representation, so no producer exports a quantile cube. Every `from_moments` quantile verdict is therefore measured on a real scalar-moments source, not on a producer's refusal to export a quantile: `matrix_cases.py::_Ingress._quantile_moments` declares the cell's quantile for replay first, exports a real randomized scalar mean over the quantile's outcome column (carrying a cluster column or a sequential registration where the cell declares one; a unit-summary producer holds its construction-time checkpoint, so the export carries that checkpoint and is never recaptured at an as-of horizon), replays it with the cell's design/plan, and reads the cell's actual `run`/`run_breakout`/`run_daily`/`run_daily_lift`/`run_asof`/`run_asof_lift`. A verdict is attributed to the stage that raised it, measured per cell: the replay's quantile `MetricSpec` declaration (built first), the mean producer's construction, the producer's export, or `from_moments`. The table covers unwindowed quantiles with `error`/`zero`/`skip`. Under `impute`, declaration raises `frame.metric.missing_impute` unless an earlier incompatible option applies: CUPED raises `frame.metric.cuped_does_apply`, and winsorization raises `frame.metric.winsorization_applies_type`. No producer is built in these cases.

| Option | `run()` | `run_breakout()` | day-axis (4 methods) |
|---|---|---|---|
| none | `evidence.unit_rows_unavailable` (a cube holds no per-unit rows) | `evidence.breakout_unavailable` | `evidence.grain_unavailable` |
| ni_margin | `readout.metric.quantile_alternative` (`r3bg`) | `evidence.breakout_unavailable` | `evidence.grain_unavailable` |
| observational | `readout.observational.quantile` (estimator refusal) | `evidence.breakout_unavailable` | `evidence.grain_unavailable` |
| cluster | `evidence.cluster_unavailable` (the producer cannot export a clustered cube) | same | same |
| sequential | `sequential.route.unsupported` from `from_moments` under `error`/`zero` (the exported construction-time checkpoint is replayed under a quantile declaration: scalar mean inference requires a mean, conversion or retention metric); `sequential.route.unsupported` under `skip` is raised earlier, by the mean producer's own registration (outcome-dependent row deletion), before any cube exists | same | same |
| cuped, winsorization, any window | declaration: `frame.metric.cuped_does_apply`, `frame.metric.winsorization_applies_type`, `frame.metric.window_days_supported` (the replay's own `MetricSpec`) | same | same |

Only `run()` can reach an estimator: breakout and day-axis requests are refused at the source gate before any estimator reads the cube, so they never carry the estimator refusals (`readout.observational.quantile`, `readout.metric.quantile_alternative`). The separate randomized quantile export still raises `source.frame.quantile_no_moments` (scenarios `audit-quantile-family` and `quantile_tied_rounded_outcomes`, `cases.py`); the matrix no longer records it for any cell. The scenario `observational_quantile_refused_at_the_readout_seam` exercises the observational `run()` leg on its own.

## Inference-route variants

The `sequential` option declares exact Bernoulli monitoring (`always_valid`) for conversion and retention and the asymptotic mean for the other metrics. A bounded retention band also runs under the asymptotic scalar-mean route, so every retention and windowed-retention `sequential` cell is enumerated a second time with `Cell.inference = "asymptotic_mean"` (`matrix.iter_asymptotic_retention_cells`; ids end in `-asymptotic_mean`). A variant cell takes the disposition of its default cell, which `test_asymptotic_retention_variant_enumerates_every_retention_sequential_cell` asserts; the full scope executes every variant, while the PR scope runs the cheapest cell per `(metric, method, sequential design)` code path and marks the other variants `exhaustive`.

The variant cells are separate from the 3,584 cells counted above. The enumeration test pins all 64 retention `sequential` cells. Three running metric/method code paths are covered by two unique PR variants; the other 62 are marked `exhaustive` in the full scope.

Variant cells: 64 (2 metrics x 4 views x 2 day boundaries x 4 missing policies), 96 legs. 12 are supported, 20 construction_limited and 32 not_expressible; none is source_limited as a cell status. 16 read data (slow) and 48 do not (fast).


| Ingress | supported | source_limited | construction_limited | not_expressible | unfinished | unsound |
|---|---|---|---|---|---|---|
| from_definitions | 16 | 0 | 8 | 72 | 0 | 0 |
| from_unit_day_artifact | 16 | 0 | 8 | 72 | 0 | 0 |
| from_unit_summary | 0 | 36 | 12 | 48 | 0 | 0 |
| from_unit_panel | 12 | 4 | 32 | 48 | 0 | 0 |
| from_switchback_panel | 0 | 36 | 12 | 48 | 0 | 0 |
| from_moments | 8 | 12 | 28 | 48 | 0 | 0 |

The 12 supported cells are unwindowed retention under `run`, `daily` and `asof` with missing `error` or `zero`, on both day boundaries; the unit summary carries no dates and refuses them at its constructor. Every other variant cell (windowed retention, `breakout`, and the `skip` and `impute` missing policies) carries its default cell's recorded dispositions.

## Tiers and cost

| Tier | Cells | Wall time (`-n 2`, measured on an arm64 laptop) |
|---|---|---|
| fast | 2,552 | about 60 s: no ingress runs or reaches the request stage; each declaration either refuses with a code or is structurally absent (a schema or keyword the ingress cannot express, with the declared field named by the error) |
| slow | 1,032 | about 11 minutes: some ingress runs, or refuses only once a request is read |

The tiers count `test_cell` items, so they total the 3,584 cells; the unparameterized disposition test (`test_every_cell_is_dispositioned_and_its_split_explained`) is not a cell and is in the fast tier on its own. A cell is slow when any of its six ingresses builds data and runs or reads a request (`Disposition.all_verdicts`), not only a warehouse route.

Every cell builds and runs each of its ingresses itself; no result is shared between cells, so a cell never depends on test order or on a sibling having run. Cells that differ only in `missing` error versus zero therefore repeat the warehouse read; that repetition is the cost of independence.

## Collapse proofs

The full scope retains every cell. The PR scope selects the cheapest cell with a running ingress per supported `(metric, method, option)` capability; missing weights rank after measured cells and ties follow matrix order. It also retains one cell per recorded preflight-refusal hazard. Those selected cells are not removed from the full matrix.

## Existing scenario cases

The registered `PARITY_CASES` keep their own scenario assertions (sequential families, encouragement/LATE, triggered daily/as-of outcomes and assignment-anchored triggered compliance across definitions and a reopened unit-day artifact, assigned and triggered sitewide impact under a declared trigger across definitions and a site-volume artifact, priors, multiplicity roles, observational covariate shapes, the observational quantile refusal, mixed-catalog checkpoint replay, and clustered assignment-integrity metadata across definitions and a reopened unit-day artifact).

`cuped_external_prediction_fixed_horizon` compares the unadjusted decision and
scalar CUPED sensitivity for the same units and saved pre-assignment scores.
Definitions bind the named continuous property with `n_pre_periods=0`; the
published artifact retains the raw scores and their binding. Summary, panel and
portable moments agree on the whole-window results; the attempted switchback
builder refuses CUPED with `source.frame.switchback.metric`.

The mixed-catalog checkpoint scenario compares the modeled conversion's rows and retained state across definitions, a reopened unit-day artifact, unit summary, unit panel, and moments replay. The first four routes export and reopen a checkpoint while preserving the unmodeled, unwindowed quantile's catalog entry and level. Explicit quantile estimation refuses with `sequential.route.unsupported`; moments replay refuses re-export with `evidence.operation_unavailable`. Switchback is source-waived: it cannot declare this quantile catalog or construct the sequential checkpoint.

## Fixture choices that bound what a cell proves

- `missing=error` cells feed the dataframe routes null-free columns (an absent input is an explicit 0); the refusal of a null under `error` is pinned by `tests/test_frame_missing.py::test_null_metric_value_refuses_naming_both_fixes`. `zero` and `skip` cells feed NULL for each input the event log has no event for, so the frame and the warehouse (where an absent event is zero) agree under `error` and `zero`, and `skip` leaves out exactly the units with a NULL input. Each input has its own set of units (per arm of 60): conversion, 10 non-purchasers (`i % 6 == 0`); revenue, 8 non-purchasers (`i % 6 == 3`; the other non-purchasers carry an explicit 0); sessions, 15 units with no session event (`i % 4 == 3`); latency, 12 units with no latency event (`i % 5 == 3`). A ratio's numerator and denominator are missing independently: neither 41 units, numerator only 4, denominator only 11, both 4, so a combined-predicate `skip` and a per-component `zero` fill each see all four. A panel carries NULL for each day with no event of an input (revenue, sessions, latency), NULL conversion on every day of a unit in the conversion set, and NULL `returned` on no-purchase days for even-indexed units (explicit 0 for odd ones). Covariate columns (`pre_revenue`, `pre_converted`) are never NULL: covariate missingness stays with the frame tests.
- `skip` runs only where the summary shape carries the metric: a panel refuses it (`frame.missing_policy.panel_skip`), so retention and windowed metrics, which need dates, are exercised under `error` and `zero` only. A `skip` cube records each arm's enrolled and observed unit counts for unclustered metrics, so it replays under `missing='skip'` with the same population; a clustered cube refuses with `evidence.cluster_unavailable`.
- `winsor_fixed` cells carry the missing inputs above. `winsor_percentile` matrix cells give every unit a positive aggregate revenue outcome, so unit-summary revenue has no missing values and its `zero` and `skip` policies read the same outcomes as `error`. Zero outcomes are exercised by the dedicated cells in `tests/test_parity_matrix.py`: `winsor-percentile-zero-inclusive-{2,3}-arm` (one zero-revenue unit per arm, bootstrap route) and `winsor-percentile-size-routed-analytic` (a 20,400-unit cloned pool past the size-route threshold, analytic route); negative outcomes refuse with `estimation.winsor.pilot_negative_outcome` (pinned in `tests/estimation/test_winsor_bootstrap.py`). Panel fixtures still carry daily NULL revenue where no purchase occurred: `zero` fills those days, while `skip` refuses with `frame.missing_policy.panel_skip`.
- A panel conversion column carries one 0/1 per unit for `run`/`asof`/`breakout` (a total reads it once) and a per-day indicator for `daily`; one frame cannot serve both, so the frame is built per view.
- Edge units are exposed at 03:00Z (22:00 the previous day under `UTC-05:00`); retention and window cells carry events whose band or window day differs by boundary, so a route bucketing in UTC fails them.
- `observational` is declared IPTW with one numeric pre-exposure covariate; `sequential` uses `asymptotic_mean` (mean, ratio) or `always_valid` (conversion, retention) with a 50/50 allocation and no explicit registration; `ni_margin` is a relative margin on a guardrail; `cluster` is 40 clusters per arm of one or two units.
- The switchback sub-case uses its own two-cycle schedule (8 units at base scale, 2 periods per cycle, 1 washout step). Whole-window unadjusted ratios compare arm rates, not parallel-arm relative lifts or averages of unit rates. Mean CUPED uses a separate forecast table with complete unit/cycle/period keys and timestamps before assignment, not a column in the responses. The two estimates have independent numeric oracles in `test_parity_matrix.py`. Ratio and conversion CUPED, day-axis views and breakouts do not follow from either success.
- The matrix uses dense switchback panels: `zero` and `skip` are not a license to fill or drop missing responses. With a separately declared complete assignment log, `tests/test_switchback_observations.py` exercises metric-local missing responses and declared complete event feeds. `tests/test_switchback_metric_inputs.py` exercises the refusal of mean CUPED without a frozen forecast. Metric-local unavailable points or intervals are not constructor refusals.
- Explicit multiplicity is construction-limited, not implied by the ability to read multiple metrics in one run: `tests/test_readouts_switchback.py::test_switchback_plan_multiplicity_refusals_precede_frame_access` exercises a plan-level `q` and a Bonferroni view correction. The `cluster` keyword remains not expressible, and sequential inference, winsorization and relative guardrail margins are still refused.
- A `from_moments` cube is exported by a producer and replayed. A retention or windowed mean, conversion or ratio metric reads dates, so the dataframe panel produces it; the panel refuses a pre-period covariate there, so a CUPED retention (unwindowed), windowed mean, windowed conversion or windowed ratio cube under `error`/`zero` is exported from `from_definitions` instead and the cell records what `from_moments` does with that cube. An unwindowed CUPED mean, conversion or ratio cube is exported from `from_unit_summary` as before. A quantile cube is never exported: see "Portable quantile cells" above. Windowed retention stops at declaration (`definition.retention.metric_window_days`) on every ingress before any cube exists. Under `skip` the warehouse route cannot declare the policy, so no producer exists and the panel's refusal stands.

## Unresolved remainder

- Option x option interactions (`PAIRS`, one ingress each) are outside the single `option` axis; not claimed.
- Sequential family variations (registered rosters, composed compliance, multi-arm), encouragement/LATE, priors and observational covariate missingness stay with the scenario cases and their own tests.
- AIPW/DML adjustment, absolute margins and one-sided alternatives other than the margin are not enumerated.
- Float tolerance is 1e-9 relative with a 1e-9 absolute floor; the matrix runs on DuckDB in memory. A divergence found only on PostgreSQL, Snowflake or BigQuery is outside this ticket (CONTRIBUTING, Backend verification).
- Refusal before data load is not asserted per cell; the gate order is pinned by `tests/test_refusal_uniqueness.py` and `tests/test_source_capabilities.py`.

## Mixed-covariate CUPED acceptance rows

The dedicated QR rows are separate from the scalar method cross product. The continuous/mixed
row `mixed-cuped-multicovariate-fixed-horizon` runs mean and ratio outcomes with method-owned
continuous and categorical covariates, impute-indicator missingness, decision roles, and the
format-13 `fitted_multicovariate` export/replay path. The six attempted constructors are
definitions, adopted unit-day artifact, unit summary, unit panel, switchback panel and portable
moments: definitions/artifact/summary/panel and moments replay are compared; switchback is
explicitly refused with `source.frame.switchback.metric`.
Portable moments replay carries the fitted identity and reuses the stored QR fit at a different
alpha. The companion
`categorical-cuped-moments-format-13` row continues to exercise categorical joint-cell
evidence and breakout dimensions; its known missing-level digest issue is not evidence for
continuous/mixed QR support.

The continuous/mixed QR row applies fixed winsorization caps and impute-indicator missingness.
Categorical breakouts are exercised across the supported definition/artifact/panel paths, with
the unit-summary and moments routes refusing to invent per-unit segment evidence. The nullable
segment estimate is pinned by
`tests/test_cuped_breakout_review.py::test_public_breakout_null_segment_uses_its_unit_rows`.
Fitted-envelope replay changes alpha while preserving the point estimate and fit-derived
standard error. Separate QR producer boundary tests cover a withheld nonpositive ratio arm,
`query.cuped.magnitude_range`, and `estimation.cuped_linear.nonfinite`:
`tests/test_warehouse_cuped_qr.py::test_ratio_qr_withholds_nonpositive_arm_before_fit`,
`test_qr_tiny_mean_large_denominator_spread_refuses_magnitude_range`, and
`test_qr_encoder_refuses_infinite_covariates_with_coded_error`. The warehouse boundaries these
rows do not express (support refusals shared with the local fit, and breakouts and exports that
never transfer unit rows) are in `tests/test_warehouse_cuped_parity.py` and
`tests/test_cuped_portable_journey.py`.

The generated capability table records scalar CUPED separately from mixed CUPED: fixed-horizon
QR is supported for definitions, unit-day artifacts, unit summaries and unit panels, while
format-13 fitted evidence supports continuous/mixed moments replay and categorical cells retain
their own aggregate replay contract. Clustering, sequential, percentile winsorization and
triggered-population status are unchanged.

## Relative-prior acceptance rows

The existing `lift_prior_*_mean_ratio_conversion_cuped` family includes
`relative_normal`, `relative_student_t` and `relative_mixture`. These compare
definitions, adopted unit-day artifacts, unit summaries, unit panels and
moments on identical mean, ratio, dense conversion and scalar-CUPED evidence.
The relative Normal case is in the pull-request covering subset; the other
families remain exhaustive.

`relative_prior_*` variants reuse the existing breakout, mature-retention,
tied-quantile, triggered-daily-lift and triggered-as-of-lift shapes. Their
source refusals are inherited, not widened: moments do not acquire quantile
or segment data, and day-axis trigger evidence is not invented on frame
sources. The row payload compares the retained model/state and scale, a
probability at nonzero relative threshold 0.03, and uncapped expected negative
lift, alongside sampling evidence and population/multiplicity identity.
Multicovariate CUPED keeps its existing posterior-unavailable reason.

Numerical construction/query inability is retained result evidence, not a
new preflight hazard. Scientific working-model calibration and independent
unit-scale density/loss certification are marked slow and remain separate
from constructor parity and the raw-outcome approximation studies.

The feature-era `relative-prior-v1/operations.json.gz` capture contains only
these eight cases: 48 constructor outcomes, including 30 successful consumer
transcripts, four source refusals and 14 absent routes. Its transcripts name
producer baseline `c2f810c94d4303a205ff11a9ef8699484b428560`, which includes
the relative-prior implementation and the landed warehouse-window fixes.
Reproduction uses `scripts/capture_evidence_identity.py` with that cutover
and repeated `--scenario` selections, then `--consumer-inputs` with the same
selections and `--baseline` commit. Existing captures are not recaptured.

The historical operation capture SHA256 values remain
`796155bf76d476f9d76577c4cf4e8d600dc68c52d999da2e1c66f73495b84c3c`
(`pre-kernel`) and
`465816e61158a11e98e94f03c5357da52030cc58075bd439289f7d14b14eb287`
(`pre-kernel-asof`). The merged inventory rejects duplicate scenario/constructor
coordinates rather than overwriting a historical outcome.
