# The core

What every feature shares, who may import what, and how a feature attaches. A *unit* is one feature's code: a folder of `increment/`, or a file that `_units.py` names. Every other file is the core. The calls a user writes are in [api.md](../api.md); how each unit computes is in its [method note](#the-method-notes).

## In one paragraph

The core owns every word a user can declare, the plan (roles, the level each test gets, selection, the verdict) and the result. A unit turns data into *cells*: estimates that can be asked for their row again under another test. The plan decides the tests and asks each cell for its row. One core file, `_units.py`, is the only place that names units.

```text
data + spec
  reading      columns or a warehouse -> moments per arm, and values where a unit needs them
  cells        the plain estimator, or the unit an option or a design names
  plan         a test per cell -> cut -> select -> cut the selected ones again -> verdict
  result       rows, frames, print, save
```

## The shared types: `cells.py`

| Type | Holds |
|---|---|
| `Moments` | the names of its columns (outcome, denominator, covariates, uptake); `n`, `ref`, exact central sums and cross sums, the third of the denominator; whole-number `successes`; `units` when `n` counts clusters; and, where a metric asks, each cluster's row (`ClusterRows`): units, totals of each column, gaps filled |
| `Units` | one row per unit, in arrival order: id, arm, cluster, segment, first exposed. Every column of `values` aligns to it |
| `Arms` | per arm the units, clusters, unassigned and mixed units, the planned shares, the scheme, and `entered`: the units of each arm by day of entry, empty when no day can be read, None without a column of days or for clusters. `sample_ratio.py` reads this alone, and checks the sizes at the end of every day |
| `Reading` | metrics; control; `Arms`; `moments` by metric, segment, date, arm and set of units (enrolled, or kept for the metric); `values(metric, date)`; `Units`; notes; and `payload`, which only the unit that filled it opens. One `Reading` per segment column and trend, so two segment columns never share a key |
| `Test` | `level`; `side`; the null, on `lift` or `diff`; its methods say what a level means (one side, a selected row, clusters, which end opens), so no unit derives it; and `use`: `alone`, `member` of a family about to be selected from, or `selected` |
| `Effect` | point, standard error, degrees of freedom, lower and upper end |
| `Row` | its keys; the arm values; `lift`, `diff` and `own` (a custom statistic), each an `Effect` or none; `scale`, which names the one shown; the p-value and the method that gave it; the counts of a conversion; `reason`; extra columns |
| `Cell` | its keys (metric, arm, segment, date, estimand); `cut(test) -> Row`; `family`; `reason`, when the counts alone already say there is no estimate; and notes on this pair of arms, given once and not again at a second cut. A unit returns a cell for every arm seen, also where it has no estimate, because families are counted from cells |

**Why `use`.** A level, a side and a null do not fix the row. The same conversion, 2,150 against 2,260 of 5,000, reads p = 0.0268 alone and p = 0.0271 as a secondary, at the same level and with the same interval, because a p-value that a selection will compare at far stricter levels must hold there. A selected one-sided row opens its far end, which no plain cut gives. The plan keeps the p-value of the first cut, unless the second cut used the exact test.

**`family`** says how the plan treats a cell. An encouragement secondary hands back three: the effect of assignment joins the family, the effect on takers is cut again when the first is selected, uptake is never split.

| `family` | Its test | What it decides |
|---|---|---|
| `member` | what the plan gives its role | primaries and guardrails |
| `follows` another cell | that cell's level, side and `use`, with a null of 0 | primaries |
| `apart` | the whole level, two-sided, a null of 0 | nothing |

**What cannot be cut again.** Sequential monitoring selects by its own rule and hands back finished rows, with the state the next look needs. A custom statistic ignores the level and reports its own.

## Files

| Core file | Holds |
|---|---|
| `cells.py` | the types above |
| `metrics.py`, `design.py`, `spec.py` | every option on the API page as plain values; the checks that need no data and belong to no unit; save and load |
| `errors.py` | the refusals: several named values, not one; a refused unit id is passed as its type, never itself |
| `moments.py` | `Moments`, adding them, exact sums, and the few functions that build or read sums; it imports only `errors` |
| `words.py` | every word a user can read: one plain sentence for each reason, note, finding and method, which `incr.explain` says |
| `tables.py` | dataframes and text tables made from rows; `Printed`, which shows an answer's tables and lines as text at a prompt and as HTML in a notebook, for results and for units |
| `numerics.py` | exact sums, the t quantile by the survival side, the lift interval, rounding outward |
| `reading.py` | asks the design for its own reader, or turns a dataframe into a `Reading` |
| `table_checks.py`, `columns.py` | the checks of a table in memory, each refused with the way to mend it; one column, whichever library holds it |
| `unit_table.py` | one row per unit: clusters, unassigned units, missing values, `cap` and `floor`, and the sums of each group |
| `summary.py` | `incr.Summary`: sums per arm without the rows, from a table or typed by the user |
| `traffic.py` | the units that would enter, and the days of a plan |
| `compare.py` | the plain estimator, callable on two arms' moments; the slope of one covariate; the rule that sends small counts to the exact test, applied at every cut; the rule for a denominator too close to zero, which looks and switchbacks call; the notes on covariate balance, few clusters and a skewed denominator; the fit of two arms over their clusters' totals |
| `exact.py` | the finite-sample conversion test |
| `pool.py` | estimates read together, each with its error, known or of given degrees of freedom: whether they differ, their spread, their pooled mean and each shrunk toward it |
| `least_squares.py` | least squares with HC2 or CR2 errors, and the columns the others do not already say; and the same over clusters' totals, with its degrees of freedom |
| `plan.py` | roles, the split of the level over metrics and arms, families with and without segments, margins, selection, the verdict |
| `sample_ratio.py` | the arm-size check, which every result and every verdict uses |
| `segments.py`, `days.py`, `planning.py` | three units built as core files; the first two return keyed moments to `unit_table.py`; `planning.py` holds the solvers' search |
| `result.py`, `analysis.py` | rows to frames, print, save; the one entry |
| `stored.py` | what the warehouse's saved tables hold, and how their values are read |
| `_units.py` | the table below, and the lazy namespaces (`incr.switchback`, `incr.health`) |

## Where each option on the API page lives

The words are in `metrics.py`, `design.py` and `spec.py`. What each one does is in:

| Option | File or unit |
|---|---|
| `alpha`, `alternative`, `fdr`, `segment_correction`, `segment_fdr`, `role`, `better`, `margin_lift`, `margin_diff` | `plan.py` |
| `arm`, `control`, `unit`, `missing`, `covariate_missing`, `cap`, `floor`, `Randomized(cluster=)`; `incr.summarize`, `incr.Summary` | `table_checks.py`, `unit_table.py`; `summary.py` |
| `by` | `segments.py` for the moments, `plan.py` for the family |
| `date`, `exposed`, `trend`, `days=`, `band=`, `incr.retention` | `days.py` |
| `Randomized(allocation=, scheme=)` | `sample_ratio.py` |
| `incr.mean`, `incr.ratio`, `incr.conversion`, and the rows of `incr.funnel` | `compare.py`; `exact.py` for `method="exact"` and small counts |
| `covariate` | one number: `compare.py`; several, or a category, and with whole clusters every covariate: the CUPED unit |
| `incr.long_term` | `surrogate/` |
| `incr.quantile` (`quantiles.py`), `incr.custom` (`statistics.py`), `prior` (`bayes.py`), `Encouragement` (`encouragement.py`), `Interleaved` (`interleaving.py`), `Observational` with `incr.observational.sensitivity` | their units, through the table below; the five in brackets are one file each |
| `Sequential` and all its keywords, `previous` | the sequential unit: `look`, and `solve` for `looks` and sizing |
| the switchback laws, `incr.switchback.draw`, `Schedule`, `unusable_chance` | the switchback unit |
| `Exposures`, `incr.measure` with its `days=`, `band=` and `pre_days=`, `incr.warehouse.load` | the warehouse unit, through `read`. There is no artifacts module: a pinned copy is a table the user saves from `exposures.units(keep=)`, or a saved `Summary` |
| `sample_size`, `power`, `mde`, `Baseline`, `Plan` | `planning.py`; its formulas in `closed_form.py`, conversions tested exactly in `exact_power.py`; and a unit's `solve` and `baseline` |
| `incr.Traffic`, `traffic=`, `weeks=`, `Plan.days` | `traffic.py`; the warehouse unit's `traffic`, the sequential unit's `stops` |
| `incr.load`; a result's `to_frame`, `row`, `save` | `result.py`, and a unit's `load` |
| a metric's `name`; `Spec.replace`, `Spec.from_dict` and saving | `metrics.py`; `spec.py`, and a unit's `load` |
| `incr.health`, `heterogeneity`, `targeting`, `surrogate`, `logged_policy`, `assignment`, `sitewide`, `overlap`, `dashboard` | units a user calls directly, as lazy namespaces |
| a surrogate index, fitted or scored, and its file | the surrogate unit, `increment/surrogate/` |

## How a unit attaches

The core knows the word; `_units.py` maps the word to a module and imports it when, and only when, the word is used. A module defines those functions it needs.
`FUNCTIONS` in `_units.py` lists them, each with its parameters and what it returns; a test holds every unit to it. Two rules are easy to miss: `needs` is asked before the data are read, once, and `read` always returns a `Reading`.

- A design's `cells` is also called once with no metric, for rows that belong to the call and not to a metric, such as uptake per arm.
- When several modules are named, the design's leads, then the metric's kind, then the covariate's. A design with its own `read` comes before a data source's.
- A value that belongs to a unit, such as a schedule or a prior, carries a `kind` word. The core stores the word and never imports the class.
- A saved result carries the names and types of its extra columns, so it reads back without the unit.

A unit that reads sums and compares no arm calls `reading.summary_of` for a table, or, given a `Summary`, `reading.check_summary`; then `reading.summary_notes`. `read_summary` shares the last two. `increment/assignment/bandits.py` is the example.

**Why a table in the core and not a registry units add themselves to.** With a registry a spec's meaning, and a saved spec's, would depend on what had been imported before. Letting the schedule or the prior carry its own methods removes some rows of the table, but cannot rebuild a saved spec in a new process or serve an option that is a plain word. The cost is one line in a core file per unit.

## Who may import what

1. No core file imports a unit. `_units.py`, and `__init__.py` for its lazy public names, alone may call `importlib`, each on names in its own table. A test loads every entry.
2. A unit imports the core and itself. The dashboard reaches the other units as a user does, by the public names of `increment`. `increment_metrics`, which not every install has, is imported by `increment/warehouse/shared.py` alone, and only for a definitions file with `metric_definitions:`.
3. What two units need goes one of three ways: it becomes a core file; it is handed over as an argument by the core or the user; or the two are one unit in one folder.

4. A class name means one thing in the whole package. A unit's own kind of a core word says whose it is: `PeriodValues`, `GroupWeights`, `SwitchbackEstimate`. The one exception is a public word, `Baseline`, which a switchback has of its own under `incr.switchback`.

`tests/test_boundaries.py` checks all but the third.

## The dependencies between units, settled

| Unit | Needed from another | Settled as |
|---|---|---|
| `sbplan`, `sb_warehouse` | `switchback`: laws, draw, arithmetic, when a schedule cannot be analysed | one unit, `increment/switchback/` |
| `sequential_sizing` | `sequential`: the boundary | one unit, `increment/sequential/` |
| `cate-targeting` | `observational`: covariate encoding, models, cross-fitting | one unit, `increment/observational/`, with `incr.targeting` as a namespace |
| `warehouse_defs`, `warehouse_reader` | each other | one unit, `increment/warehouse/`, producing a `Reading`; its files read definitions, events and exposures |
| CUPED, sequential and switchbacks in the warehouse | the warehouse | it collects what `needs` names; the estimator is the one a dataframe reaches |
| `encouragement`, `sequential` | the CUPED slope for a pair of arms | one covariate is in `compare.py`; several and categorical ones, and with whole clusters every covariate, stay in the CUPED unit |
| `encouragement`, `observational`, `heterogeneity`, sizing of conversions | the exact conversion test | a core file, `exact.py` |
| `winsor` | nothing | a clip and two counts in `unit_table.py` and in the warehouse's SQL; no unit of its own |
| `sitewide` | site totals; the sample-ratio test | takes an `Exposures`; the test is `sample_ratio.py` |
| `overlap` | assignment's evaluator; warehouse reading | takes a compiled assignment and an `Exposures`; returns rows, and the dashboard draws them |
| `quantile` | nothing: its note (§11) shows that exact bounds on a logarithm change no result | `quantiles.py`, one file; a module named `quantile` would replace the function |
| `srm-health` | `switchback`: the laws, to check a schedule; `sequential`: the boundary of the balance check | the schedule's `Arms` carry the counts and shares its law plans; the balance check is always-valid by a rule of its own, which the health note states |
| `cuped` | `observational`: the test for a null cell | a core function in `columns.py` |
| `specification` | the options of every unit | dissolves: words and general checks in `spec.py`, a unit's own rules in its `check`, saved values in its `load` |
| `store` | the specification | saving one result is `result.py`. Keeping many runs, their history and the decision log stays a small unit over saved results; the API page still needs its calls |

## Rulings

Made while 0.2 was written to give the numbers of 0.1. "Listed" means that [differences.md](../differences.md) says so.

- **Same behaviour first.** The core accepts what 0.1 accepts, including levels outside the engineering standard's range. Narrowing it is a listed change later.
- **A metric with no role** is tested on the call's side (with a margin, on its better side), reported unadjusted and decides nothing, in every call. That is 0.1's `exploratory_metrics`, except that those stay two-sided under a one-sided plan. 0.1's dataframe route makes metrics the plan does not name secondaries: that is spelled `role="secondary"`, and the comparison with 0.1 translated it.
- **A margin may sit on any metric that says which way is better**, as in 0.1: the null moves and the test is one-sided, for not being worse. One listed difference: under a one-sided plan 0.1 keeps the plan's side for a secondary with a margin, so it can test for harm and report it as a discovery (decisions note, defect 3). So a migration can ask "is it no worse?" as its primary question. A guardrail must have one. A one-sided `alternative` against a primary's better side is refused, margin or not.
- **Rows by segment use the whole level**: `by=` splits it over neither primaries nor arms. Under `"fdr"` the segments of all metrics form one family; under `"bonferroni"` each metric forms its own; metrics with no role form a further one, and long-term rows with no role another. A sequential plan splits a primary's level over primaries and arms by segment too. All as in 0.1.
- **One segment never refuses a call.** In 0.1 a single one-unit arm, or a covariate that is constant within one segment, refuses every segment under some corrections, and a sensitivity row without a lift vanishes. Here that row reads its reason and the others stand; these calls are listed.
- **One metric never refuses the others** when its trouble shows only in the outcomes: a metric with too few units or without a known spread, or a CUPED denominator that adjusts to zero or below, gives its own row a reason. A secondary like that still counts in its family and is never selected, which can only make the selection stricter. In 0.1 the whole call is refused; these calls are listed.
- **One rule for labels** of arms and segments, whatever the dataframe library: `true` and `false`, whole floats without `.0`, numbers in numeric order. In 0.1 they differ between libraries.
- **A selected one-sided secondary** shows one end on the lift, as in 0.1; its difference shows both ends, or one at a look.
- **A one-sided row that was not selected** shows both ends, with few conversions and at a look, where 0.1 shows the end it was tested at; listed.
- **Clusters with a control mean at or below zero** are treated as without clusters: no lift, reason `nonpositive_mean`, the difference shown. 0.1 shows a lift over a negative base, whose sign contradicts the arm values. A listed difference.
- **Whole numbers above 2**53** are read as floats in every library, as in 0.1.
- **A row whose lift is withheld** is on `scale="diff"`; what 0.1 leaves empty stays empty, with its reason. A conversion tested exactly is the exception: with nobody in control converting, it stays on the lift, with a lower end and no estimate; a selected row tested for a decrease alone has no end ([method](methods/conversion_exact.md)).
- **A confidence set in two pieces** has the reason `disconnected_interval`.
- **Improvements that change a number** wait in [later.md](later.md), and are made one at a time, each with a line in the [release history](../reference/release-history.md).

## The method notes

[methods/](methods/) has one note for each unit: the formulas, the published procedure behind them, every refusal, and what was measured. A change of a formula changes its note.

Most were written to state what release 0.1 computed, because 0.2 had to give the same numbers first. They stay because the derivations and the limits still hold. To read one:

- **0.1** is the package before 0.2, at the tag `answer-key-2026-12-25`. File keys, `file:line`, and the tests, pages and campaigns a note names without `increment/` in front are files of 0.1: `git show answer-key-2026-12-25:increment/frame.py`.
- **A saved call** is one of the calls that were run on 0.1 and kept with their answers. A name such as `directed.small_alpha` is one of them. A script that follows only the note gave the same numbers from the raw inputs. Neither the calls nor the scripts are in the repository.
- **What 0.2 does otherwise** is in the note, and for a user in [differences.md](../differences.md).
- "plain §4" is section 4 of `methods/plain.md`, and so for every note.
