# The declared analysis: where today's checks went

Today an `Experiment` holds the design, metrics, plan, views and source of an analysis; `runnable(experiment, metric)` says before any data is read what cannot run; `to_json` and `from_json` save it. In the new package this is `incr.Spec`: the keywords of `analyze` as one value. Making it refuses whatever can be refused without data, so there is no second call to ask. The unit computes nothing, so this note is a table of checks.

**File keys**, under `increment/`: `exp` kernel/experiment.py · `res` kernel/resolver.py · `chk` _runnability.py · `sch` kernel/schema.py. Counts are of `pilot/cases/specification_old.json.xz`: 76 calls, 1,494 refusals inside `runnable` results and 454 raised, by code.

## 1. When a check runs, new

| Stage | Call | Has seen |
|---|---|---|
| metric, design | `incr.mean(...)`, `incr.Randomized(...)` | its own keywords |
| declared | `incr.Spec(...)`, and first in `analyze` | all keywords together, and each unit's `check` |
| named | first in `analyze`, before the table is opened (`spec.names()`) | which columns are named; what the data says of itself |
| data | `analyze` | the table |

One fault is raised at a time, as an error whose `route` is the change to make. Today all known refusals are returned in one list, for each of six estimators.

## 2. The declared part and its form

| Today | Where | New |
|---|---|---|
| ids, views or sources missing or repeated | `exp:377-406`, `exp:495-499` | nothing of the kind to declare; `metrics=[]` and repeated names are refused |
| options of a run saved with it: metrics, prior, methods, scale, estimands, population | `exp:396-398`, `chk:359-420` | keywords of the metric or of the spec; an unknown one in a file is refused |
| frozen, equal by value, with a hash | `exp:422`, `exp:517` | frozen, equal by value. No hash of a plan, and none is needed: a look carries its plan, a kept result its spec |
| `to_json`, `from_json`: canonical JSON, exact integers, no NaN, no repeated keys | `exp:426-495` | `spec.save(path)`, `incr.load(path)`, `to_dict`, `from_dict`. The file's format number is checked, and the spec is made again, so every rule holds for an edited file |
| metrics reopen in alphabetical order, and the run's identity changes | ran: `directed.metric_order_after_saving` | the order is kept |
| a function (a learner) cannot be saved: 44 | `exp:152-154` | refused by `save`, with the option to leave out |
| `source_refs` with digest, columns and capabilities; experiment and reader must match: 9 | `exp:69-145`, `res:77-90` | data and spec meet in one call; there is no pair to match. Another table is noticed by a missing column, not by a digest |
| `compile()`, `provides`, the two identity hashes | `exp:527-611` | internal to today's reader; not carried |

## 3. The checks of `runnable` and of `run`, by code

The counts add up to 1,494 and 454. "Refused at" is the stage in section 1. Every line was run on the new package (`pilot/evidence/core/code/specification/{checks,codes}.py`), except those marked "nothing to ask".

| Today's code | Runnable + raised | Refused at | New code, or why there is none |
|---|---|---|---|
| `evidence.grain_unavailable`: rows by day without days | 621 + 14 | named; a summary: data | `missing_option` `date`; `unsupported` `trend` |
| `facade.analysis.trigger_unsupported` | 137 + 20 | nothing to ask | a trigger is `incr.Exposures(trigger=)`; a table has no word for it |
| `evidence.breakout_unavailable`, `facade.analysis.undeclared_breakout` | 124 + 6 | data | a segment need not be declared: any column serves. `unknown_column` `by`; a summary not split by it: `unsupported` `by` |
| `estimation.engine.method_name_observational` | 116 | nothing to ask | a method of adjustment is an option of `Observational` only; an unknown one: `invalid_option` `method` |
| `kernel.run.execution_unavailable`: `through_day`, `day_domain`, cohort time, completion on a view without it | 112 + 51 | nothing to ask | words that no reader of today serves either. Whole windows by day are `trend="completed"` |
| `readout.contrast.override`: a prior or a method on a switchback | 90 | declared | `unsupported` `prior`, `covariate` |
| `facade.analysis.contrast_unavailable`: days or segments of a switchback | 52 + 17 | declared | `unsupported` `trend` |
| `estimation.engine.method_covariates`, `...cuped_linear_covariates` | 53 | metric | the covariate is the option; an empty list: `invalid_option` |
| `sequential.route.unsupported`, `sequential.source.invalid` | 38 | declared | `unsupported` `sequential` (design), `covariate` |
| `readout.observational.quantile`, `readout.metric.quantile_grain`, `readout.view.observational`, `facade.analysis.observational_day_axis` | 33 + 3 | declared | `unsupported` `design`, `trend`, `by` |
| `evidence.unit_rows_unavailable`, `evidence.operation_unavailable`: sums cannot serve it | 18 | data, before a sum is read | `unsupported` `metrics`, with the call on the table |
| `readout.assignment.estimands`, `readout.estimands.unknown`, `identification.encouragement.exclusion_required` | 21 + 2 | nothing to ask | a row for each effect the design allows; without `exclusion=` there is no effect on takers |
| `readout.*.value_scale` | 18 + 1 | nothing to ask | every row has the lift and the difference |
| `facade.analysis_config.unknown_metric_declared`, `...exploratory_metric_unavailable` | 9 + 49 | data; sizing: declared | `unknown_column`; `unknown_metric` |
| `facade.analysis.exploratory_metrics_*` | 0 + 12 | allowed now | a metric without a role is exploratory, on every source and beside looks |
| `kernel.scope.family_mismatch`: a switchback view of an experiment with arms | 8 + 2 | nothing to ask | the design decides |
| duplicate metric or method names | 10 | declared | `duplicate_metric_name` |
| `definition.shared.metric_unsupported` | 7 | nothing to ask | a warehouse analysis is one statement, so nothing is captured apart |
| `breakout.retention.unbounded`, `facade.analysis.encouragement_daily_late`, `readout.inference.disjoint_slices` | 11 | declared | `unsupported` `band`, `trend`; `days` or `trend` |
| `arm.adjustment.cluster_cuped`, `arm.metric.quantile_cuped` | 3 | declared; metric | `unsupported` `covariate` |
| `readout.metric.percentile_winsorization` | 1 | metric | no such option; the route is `cap=<a fixed value>` |
| `plan.guardrail.margin_required` | 0 + 8 | metric | `missing_option` `margin_lift`: a guardrail cannot lose its margin in a file either |
| `definition.inference.always_valid_metric_type` | 0 + 2 | declared | `unsupported` `metrics` |
| `design.mechanism_unsupported` | 6 + 2 | declared | `invalid_option` `design` |
| `kernel.scope.invalid`, `model.field.*` | 2 + 43 | metric, declared | `invalid_option`, `out_of_range`; an unknown keyword of `Spec` is Python's `TypeError` |
| `kernel.request.*` | 0 + 96 | declared, or on loading | `invalid_option`, `unreadable`, `stale_artifact` |
| `source.frame.constructor`, `source.frame.sequential_exposure_date` | 0 + 4 | named | `missing_option` `date`, `exposed` |
| `source.frame.cluster_labels`, `non_finite`, missing values, no treatment arm, overflow | 0 + 7 | data | `split_cluster`, `missing_values`, `too_few_arms`, `not_representable` |
| `sequential.capture.required` | 0 + 4 | nothing to ask | no separate capture: the first look is a call |
| `kernel.run.reader_*` | 0 + 20 | data | `invalid_option` `data`. There is no reader to close |
| `kernel.definitions.catalog_*` | 0 + 21 | nothing to ask | no saved catalog: `incr.warehouse.load(path)` without a connection gives and checks the `Spec` |
| `source.switchback.*`, `source.frame.switchback.assignment` | 4 | the law, declared | the switchback unit's own checks |
| `kernel.method.implementation_ref_missing`, `artifact.digest.*`: a function or another value that no file holds | 0 + 48 | declared, or by `save` | `invalid_option`; `unsupported`, with the option to leave out |
| `kernel.provider.*`: the experiment and the reader do not match | 0 + 9 | nothing to ask | data and spec meet in one call |
| `kernel.run.invalid_input`, `sequential.registration.invalid`, `source.native.trigger_evidence_required` | 0 + 3 | nothing to ask | a saved `store` option; a plan passed beside replayed moments; evidence of a snapshot for a trigger, which one statement does not need |
| `results.readout.*`, `store.*` | 0 + 10 | | a result has one reading; the store's note |

**Declarations, whole.** The 32 frame declarations of `runnable.declarations*`, alone and with five views, are 172 cases. Today refuses 135 of them; the new package refuses 118, all but one before it opens the table (a cluster in two arms). The 17 it runs: 14 ask for a segment that was not declared beforehand, 2 lacked a capture, 1 lacked the exclusion statement and now gives the effect of assignment. Of the 37 that today lets pass, 11 are refused at declaration: section 4, lines 1 and 2.

## 4. What a user loses

| Lost | Route |
|---|---|
| Averages of each arm by day under an encouragement with an exclusion statement, an observational design or looks (`View.daily(values=True)`, `View.asof(values=True)`): 10 cases | the same call without `design=` or `sequential=`: `control` and `treatment` on rows by day |
| A cap at a percentile of the analysed table | `cap=<a fixed value>`, from earlier data |
| All faults at once, for every estimator, as a list | one at a time, each with its route |
| What is not known without the source (`unknown`), and what waits for the data (`deferred_checks`) | the table in section 1 is the same for every call |
| Checking against the saved columns of a warehouse offline | the definitions are checked without a connection; column names and types when the call is made |
| `with_views`: several readings in one run | a call per reading, or `incr.summarize` once |
| A digest that ties a saved declaration to its data | `result.provenance["source"]`, where the source has an identifier |
| `increment.kernel.schema` | a catalog of column types that nothing in today's package reads and no page documents (`sch:17-123`): nothing |

`resolve`, `kernel.contracts` and `kernel.schema` are used by the calls `runnable.resolve`, `experiment.*`, `schema.*` and `directed.stale_schema_catalog`, and are under no promised name (`tests/public_exports.txt`): described here, not carried.
