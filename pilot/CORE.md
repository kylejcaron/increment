# The core

What every feature shares, who may import what, and how a feature attaches. It rests on part 14 of the units' notes, first the plain one (`pilot/features/plain/method.md`). The calls a user writes are in [API.md](API.md); the units are in [FEATURES.md](FEATURES.md).

**Status:** ready to build from. An independent reviewer walked seven promised calls through the first draft and broke five; its re-check of the second asked for nine edits, all made here.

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

Written first, because every lane builds against them.

| Type | Holds |
|---|---|
| `Moments` | the names of its columns (outcome, denominator, covariates, uptake); `n`, `ref`, exact central sums and cross sums, the third of the denominator; whole-number `successes`; `units` when `n` counts clusters |
| `Units` | one row per unit, in arrival order: id, arm, cluster, segment, first exposed. Every column of `values` aligns to it |
| `Arms` | per arm the units, clusters, unassigned and mixed units, the planned shares and the scheme. `sample_ratio.py` reads nothing else |
| `Reading` | metrics; control; `Arms`; `moments` by metric, segment, date, arm and set of units (enrolled, or kept for the metric); `values(metric, date)`; `Units`; notes; and `payload`, which only the unit that filled it opens. One `Reading` per segment column and trend, so two segment columns never share a key |
| `Test` | `level`; `side`; the null, on `lift` or `diff`; its methods say what a level means (one side, a selected row, clusters, which end opens), so no unit derives it; and `use`: `alone`, `member` of a family about to be selected from, or `selected` |
| `Effect` | point, standard error, degrees of freedom, lower and upper end |
| `Row` | its keys; the arm values; `lift`, `diff` and `own` (a custom statistic), each an `Effect` or none; `scale`, which names the one shown; the p-value and the method that gave it; the counts of a conversion; `reason`; extra columns |
| `Cell` | its keys (metric, arm, segment, date, estimand); `cut(test) -> Row`; `family`; `reason`, when the counts alone already say there is no estimate; and notes on this pair of arms, given once and not again at a second cut. A unit returns a cell for every arm seen, also where it has no estimate, because families are counted from cells |

**Why `use`.** A level, a side and a null do not fix the row. The same conversion reads p = 0.0201 alone and p = 0.0236 as a secondary, at the same level and with the same interval, because a p-value that a selection will compare at far stricter levels must hold there. A selected one-sided row opens its far end, which no plain cut gives. The plan keeps the p-value of the first cut, unless the second cut used the exact test.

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
| `tables.py` | dataframes and text tables made from rows, for results and for units that answer with a table |
| `numerics.py` | exact sums, the t quantile by the survival side, the lift interval, rounding outward |
| `reading.py` | asks the design for its own reader, or turns a dataframe into a `Reading` |
| `table_checks.py`, `columns.py` | the checks of a table in memory, each refused with the way to mend it; one column, whichever library holds it |
| `unit_table.py` | one row per unit: clusters, unassigned units, missing values, `cap` and `floor`, and the sums of each group |
| `summary.py` | `incr.Summary`: sums per arm without the rows, from a table or typed by the user |
| `compare.py` | the plain estimator, callable on two arms' moments; the slope of one covariate; the rule that sends small counts to the exact test, applied at every cut; the notes on covariate balance, few clusters and a skewed denominator |
| `exact.py` | the finite-sample conversion test |
| `plan.py` | roles, the split of the level over metrics and arms, families with and without segments, margins, selection, the verdict |
| `sample_ratio.py` | the arm-size check, which every result and every verdict uses |
| `segments.py`, `days.py`, `planning.py` | three units built as core files; the first two return keyed moments to `unit_table.py`; `planning.py` holds the solvers' search |
| `result.py`, `analysis.py` | rows to frames, print, save; the one entry |
| `_units.py` | the table below, and the lazy namespaces (`incr.switchback`, `incr.health`) |

**Size.** At most 6,000 lines before `exact.py`, `segments.py`, `days.py` and `planning.py`, whose notes set theirs. The notes' own estimates add up to about 3,200, but the one finished unit came to 1.8 times its estimate. This replaces the shared machinery (58,814 lines today) and `plain` and `decisions` (17,287).

## Where each option on the API page lives

The words are in `metrics.py`, `design.py` and `spec.py`. What each one does is in:

| Option | File or unit |
|---|---|
| `alpha`, `alternative`, `fdr`, `segment_correction`, `segment_fdr`, `role`, `better`, `margin_lift`, `margin_diff` | `plan.py` |
| `arm`, `control`, `unit`, `missing`, `covariate_missing`, `cap`, `floor`, `Randomized(cluster=)`; `incr.summarize`, `incr.Summary` | `table_checks.py`, `unit_table.py`; `summary.py` |
| `by` | `segments.py` for the moments, `plan.py` for the family |
| `date`, `exposed`, `trend`, `days=`, `incr.retention` | `days.py` |
| `Randomized(allocation=, scheme=)` | `sample_ratio.py` |
| `incr.mean`, `incr.ratio`, `incr.conversion` | `compare.py`; `exact.py` for `method="exact"` and small counts |
| `covariate` | one number: `compare.py`; several, or a category: the CUPED unit |
| `incr.quantile` (`quantiles.py`), `incr.custom` (`statistics.py`), `prior` (`bayes.py`), `Encouragement` (`encouragement.py`), `Observational` with `incr.observational.sensitivity` | their units, through the table below; the four in brackets are one file each |
| `Sequential` and all its keywords, `previous` | the sequential unit: `look`, and `solve` for `looks` and sizing |
| the switchback laws, `incr.switchback.draw`, `Schedule`, `unusable_chance` | the switchback unit |
| `Exposures`, `incr.measure`, `incr.warehouse.load` | the warehouse unit, through `read`. There is no artifacts module: a pinned copy is a table the user saves from `exposures.units(keep=)`, or a saved `Summary` |
| `sample_size`, `power`, `mde`, `Baseline`, `Plan` | `planning.py`; its formulas in `closed_form.py`, conversions tested exactly in `exact_power.py`; and a unit's `solve` and `baseline` |
| `incr.load`; a result's `to_frame`, `row`, `save` | `result.py`, and a unit's `load` |
| a metric's `name`; `Spec.replace`, `Spec.from_dict` and saving | `metrics.py`; `spec.py`, and a unit's `load` |
| `incr.health`, `heterogeneity`, `targeting`, `logged_policy`, `assignment`, `sitewide`, `overlap`, `dashboard` | units a user calls directly, as lazy namespaces |

## How a unit attaches

The core knows the word; `_units.py` maps the word to a module and imports it when, and only when, the word is used. A module defines those of these functions it needs:

| Function | Called for |
|---|---|
| `check(spec)` | the unit's own rules on what may be combined, before data is read |
| `needs(metric, spec, schema)` | what to collect: extra columns, moments or values, enrolled or kept units. Data is read once. The schema says whether a covariate is a number or a category |
| `cells(reading, metric, spec)` | `covariate`, `incr.quantile`, `incr.custom`, `Encouragement`, `Observational` |
| `read(data, spec, needs)` | a switchback schedule, which has its own table shape, and a data source: an `Exposures`, an Ibis table. It always returns a `Reading`; a schedule's carries its panel as the `payload` |
| `add(row, metric, test)` | `prior`: extra columns from the row's own point and error, so an adjusted row gets an adjusted answer |
| `look(reading, spec, previous)` | `sequential=`, `previous=` |
| `solve(request)` | `sample_size`, `power`, `mde` for a design or metric with its own arithmetic |
| `baseline(data, metric, spec)` | `incr.Baseline.from_data` |
| `load(saved)` | a value or a state of the unit inside a saved spec or result |

- A design's `cells` is also called once with no metric, for rows that belong to the call and not to a metric, such as uptake per arm.
- When several modules are named, the design's leads, then the metric's kind, then the covariate's. A design with its own `read` comes before a data source's.
- A value that belongs to a unit, such as a schedule or a prior, carries a `kind` word. The core stores the word and never imports the class.
- A saved result carries the names and types of its extra columns, so it reads back without the unit.

**Why a table in the core and not a registry units add themselves to.** With a registry a spec's meaning, and a saved spec's, would depend on what had been imported before. Letting the schedule or the prior carry its own methods removes some rows of the table, but cannot rebuild a saved spec in a new process or serve an option that is a plain word. The cost is one line in a core file per unit.

## Who may import what

1. No core file imports a unit. `_units.py`, and `__init__.py` for its lazy public names, alone may call `importlib`, each on names in its own table. A test loads every entry.
2. A unit imports the core and itself. The dashboard imports `incr` as a user does, and only its public names.
3. What two units need goes one of three ways: it becomes a core file; it is handed over as an argument by the core or the user; or the two are one unit in one folder.

`pilot/tests/test_boundaries.py` checks that units do not import each other. It must grow to check the rest of 1 and 2 with the first core code.

## The dependencies between units, settled

| Unit | Needed from another | Settled as |
|---|---|---|
| `sbplan`, `sb_warehouse` (`sbplan_sim` is retired) | `switchback`: laws, draw, arithmetic, when a schedule cannot be analysed | one unit, `incr/switchback/` |
| `sequential_sizing` | `sequential`: the boundary | one unit, `incr/sequential/` |
| `cate-targeting` | `observational`: covariate encoding, models, cross-fitting | one unit, `incr/observational/`, with `incr.targeting` as a namespace |
| `warehouse_defs`, `warehouse_reader` (`artifacts` is retired) | each other | one unit, `incr/warehouse/`, producing a `Reading`; the pilot's `warehouse.py` moves there |
| CUPED, sequential and switchbacks in the warehouse | the warehouse | it collects what `needs` names; the estimator is the one a dataframe reaches |
| `encouragement`, `sequential` | the CUPED slope for a pair of arms | one covariate is in `compare.py`; several and categorical ones stay in the CUPED unit |
| `encouragement`, `observational`, `heterogeneity`, sizing of conversions | the exact conversion test | a core file, `exact.py` |
| `winsor` | nothing | a clip and two counts in `unit_table.py` and in the warehouse's SQL; no unit of its own |
| `sitewide` | site totals; the sample-ratio test | takes an `Exposures`; the test is `sample_ratio.py` |
| `overlap` | assignment's evaluator; warehouse reading; the dashboard's theme | takes a compiled assignment and an `Exposures`; returns rows, and the dashboard draws them |
| `quantile` | nothing: its note (§11) shows that exact bounds on a logarithm change no result | `quantiles.py`, one file; a module named `quantile` would replace the function |
| `srm-health` | `switchback`: the laws, to check a schedule; `sequential`: the boundary of the balance check | the schedule's `Arms` carry the counts and shares its law plans; the balance check is always-valid by a rule of its own, which the health note states |
| `cuped` | `observational`: the test for a null cell | a core function in `columns.py` |
| `specification` | the options of every unit | dissolves: words and general checks in `spec.py`, a unit's own rules in its `check`, saved values in its `load` |
| `store` | the specification | saving one result is `result.py`. Keeping many runs, their history and the decision log stays a small unit over saved results; the API page still needs its calls |

## Rulings

- **Same behaviour first.** The core accepts what today accepts, including levels outside the engineering standard's range. Narrowing it is a listed change later.
- **A metric with no role** is tested on the call's side (with a margin, on its better side), reported unadjusted and decides nothing, in every call. That is today's `exploratory_metrics`, except that those stay two-sided under a one-sided plan. Today's dataframe route makes metrics the plan does not name secondaries: that is spelled `role="secondary"`, and the comparison with today translates it.
- **A margin may sit on any metric that says which way is better**, as today: the null moves and the test is one-sided, for not being worse. One listed difference: under a one-sided plan today keeps the plan's side for a secondary with a margin, so it can test for harm and report it as a discovery (decisions note, defect 3). So a migration can ask "is it no worse?" as its primary question. A guardrail must have one. A one-sided `alternative` against a primary's better side is refused, margin or not.
- **Rows by segment use the whole level**: `by=` splits it over neither primaries nor arms. Under `"fdr"` the segments of all metrics form one family; under `"bonferroni"` each metric forms its own; metrics with no role form a further one. A sequential plan splits a primary's level over primaries and arms by segment too. All as today.
- **One segment never refuses a call.** Today a single one-unit arm, or a covariate that is constant within one segment, refuses every segment under some corrections, and a sensitivity row without a lift vanishes. Here that row reads its reason and the others stand; the comparison lists these calls.
- **One metric never refuses the others** when its trouble shows only in the outcomes: a quantile with too few units, or a CUPED denominator that adjusts to zero or below, gives its own row a reason. A secondary like that still counts in its family and is never selected, which can only make the selection stricter. Today the whole call is refused; the comparison lists these calls. For means, ratios and conversions a secondary with too few units still refuses the selection, as today.
- **One rule for labels** of arms and segments, whatever the dataframe library: `true` and `false`, whole floats without `.0`, numbers in numeric order. Today they differ between libraries.
- **A selected one-sided secondary** shows one end, as today.
- **Clusters with a control mean at or below zero** are treated as without clusters: no lift, reason `nonpositive_mean`, the difference shown. Today shows a lift over a negative base, whose sign contradicts the arm values. A listed difference.
- **Levels below 1e-100** are refused; today answers. A listed difference that removes our own t quantile.
- **Whole numbers above 2**53** are read as floats in every library, as today.
- **A row whose lift is withheld** is on `scale="diff"`; what today leaves empty stays empty, with its reason.
- **A confidence set in two pieces** has the reason `disconnected_interval`.
- **Improvements that change a number** wait in [LATER.md](LATER.md). Defects in today's behaviour are fixed after the comparison with today ends, one listed change at a time.

## Order of building

1. `cells`, `errors`, `metrics`, `design`, `spec`, `numerics`, and `_units` with an empty table, because `spec` calls a unit's `check` and `load`: the contract, one lane.
2. Side by side, in separate files: `reading` (now five files); `compare`; `exact`; `plan` with `sample_ratio`. Two of every five saved plain calls hold an exact row, so the core cannot be proved without `exact`.
3. `result`, `analyze`; then `segments`, `days`, `planning`.

## What this does not settle

- Whether the warehouse can collect everything `needs` names in one statement; a categorical covariate may need its levels read first. The warehouse notes will say.
- A sequential plan under an encouragement design, which works today: which module leads. The sequential note decides, with the format of a look's saved state.
- An adjustment fitted before the data arrive (`fit_predeclared_adjustment` today): an option of `Sequential`, or a route in which the user subtracts it and passes the column. The sequential note shows whether the two agree.
- The sizes of `exact`, `segments`, `days` and `planning`.
