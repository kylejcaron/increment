# A statistic of your own: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) does with a comparison a user writes: `run(experiment, reader, comparisons={metric: [comparison, ...]})`. The package picks units, values and arms, asks the user's code once per slice, checks the answer and shows it. It computes no statistic itself, so this note has few formulas and many rules.

**File keys**, under `increment/`: `cmp` comparisons.py · `rc` readouts/_comparisons.py · `load` _evidence_loaders.py · `ref` _evidence_refusals.py · `fr` frame.py · `run` _run.py. `gc` is `docs/guides/custom-comparisons.md`. "Ran" names a saved call of `pilot/cases/custom_comparisons_old.json.xz` that shows the rule; "read, not run" says none does.

**Notation.** `fn` the user's function; `t`, `c` the values of a treatment arm and of control in one slice; a *slice* is the whole table, or one day of a daily or cumulative reading.

**Where the line is drawn.** Reading a table and missing values: `docs/development/methods/plain.md` ("plain"). Which units count on a day and their values there: `docs/development/methods/days.md` ("days"). What a warehouse collects: the warehouse notes. A learner of one's own belongs to the observational unit.

## 1. What a user can bring today, and the one way kept for each

| Today | Who needs it | Kept as |
|---|---|---|
| `PairwiseComparison.compare(treatment, control)` | a test of two samples: Mann-Whitney, Welch, a permutation test | `incr.custom(column, fn)`, `fn(treatment, control)` |
| `UnitComparison.evaluate(units, control=, treatments=)` | a statistic that needs all arms at once, or unit ids | `incr.custom(column, fn, takes="units")`, `fn(units, control)` |
| `ComparisonResult(estimate=, p_value=, lower=, upper=, level=)` | the answer | a dict with `estimate`, `p_value`, `lower`, `upper`, `confidence` (today's `level`) |
| `ComparisonUnavailable(reason)` | "I have no answer here" | a dict with `reason` |
| `name` on the class or the instance; the class name by default | telling two apart | `name=` on the metric; the column by default. Two metrics of one name are refused, as two comparisons of one name are today |
| `grains`, a subset of total, daily, as-of | leaving out slices | none. A call has one kind of rows, `trend=`; leave the metric out of the calls where it is not wanted |
| the request beside a built-in metric | a statistic beside the usual row | the metric beside `incr.mean(column)` in one call |
| comparing two arms of which neither is control | arm against arm | `control="<the other arm>"`; or `takes="units"` |
| a data source of one's own (`EvidenceProvider`) | other storage | not this unit: a dataframe, an Ibis table or a summary (`docs/api.md`) |

**Where the documents and the code disagree** (code and saved results win):

| Document says | Code does | Evidence |
|---|---|---|
| "Empty controls and treatments produce `empty_control` and `empty_arm`" (`gc`, last section) | Without control units every treatment says `empty_control`, also one with no units itself | ran: `unavailable.empty_arms_by_day` |
| A clustered design refuses with `comparison.design_unsupported` | On a panel `evidence.cluster_unavailable`, when it is bound; the named code comes from one row per unit only | ran: `refusals.design` |
| Retention refuses with `comparison.metric_unsupported` | On one row per unit `source.frame.constructor`, when it is bound | ran: `refusals.metric_kind` |
| Treatments come "in allocation order, or sorted ... when no allocation is declared" (`cmp:104-119`) | A reopened unit-day artifact sorts them although an allocation is declared | ran: `ingress.parity` |
| "Non-finite output becomes `non_finite_result`" | A whole number no float holds (`10**400`) raises `OverflowError` in the constructor, and a run refuses with `comparison.evaluate_failed` | ran: `options.result_values` |

**Behaviour that looks like a defect** (each ran, unless marked):

1. An infinite bound takes the whole row: a one-sided interval as SciPy gives it (`high=inf`) loses its estimate and p-value too (`options.result_values`).
2. The refusal for wrong arms prints two Python sets, whose order changes between processes; `context.treatment` has four shapes (`refusals.evaluate_output`, `directed.wrong_arms_named`).
3. An unknown `to_frame(backend=)` gives polars instead of refusing (`options.to_frame`).
4. A blank name or a blank reason `" "` is accepted, an empty one refused (`options.name`, `options.result_values`).
5. The refusal of a view by segment calls it "total view" (`refusals.no_runnable_view`).
6. Day labels such as `d1`, and whole numbers as days, refuse the call that asks for days, although the built-in rows serve them: `breakout.coerce_type_datetime` (`edges.day_axis`).
7. Results of one's own are not saved with a run (`guide.store_builtins_only`): documented, but a stored run then differs silently from the one on screen.

## 2. The values `fn` is given

One number per unit, 64-bit floats, for the units of the slice.

| Slice | The value of a unit |
|---|---|
| one row per unit | the column |
| unit and day, whole table | the correctly rounded sum of the unit's rows from its exposure on (days §2.3). A declared conversion with more than one 1 in a unit's days is refused, with or without a statistic of one's own (ran: `directed.conversion_on_several_days`) |
| a day, `daily` | that day's value, 0 without a row, for units exposed by that day |
| a day, as-of | the sum of the days from exposure up to it, for units exposed by that day |
| warehouse, artifact | the metric's aggregate over the unit's window; whole-window rows only (`ref:477`, `rc:260-271`) |

- **Missing** values follow the metric's rule before `fn` sees anything (plain §1.3): `zero` counts them as 0, `skip` leaves the unit out, the default refuses. NaN is missing; an infinity is refused (ran: `edges.missing`, `edges.values`).
- A pre-experiment covariate changes nothing: `fn` gets the plain values (ran: `combo.cuped`).
- A window of days (`window_days`) is served from a warehouse and an artifact, and refused on a dataframe (`rc:266-271`; ran: `ingress.warehouse_windowed`).
- A column of booleans is 0 and 1, whole numbers past 2^53 are not taken (`edges.values`; the new reader rounds them, plain).

**What `fn` receives**

| Form | Arguments |
|---|---|
| two arms | `t` and `c`, one-dimensional float arrays: fresh copies for every pair, so that a function that sorts or overwrites them harms no other (`cmp:145-148`; ran: `directed.pairwise_arrays`) |
| all arms | every unit of the slice: id, arm label, value, in one order; and control's label. Only arms with a unit in the slice (`rc:381`) |

**Order.** Units come in the order of the data, not sorted (`load:406-447`). A statistic that adds floats moves in its last digits when the rows are shuffled, and one that draws random numbers gives another draw (ran: `edges.row_order`, `edges.values`). With `exposed=` the new reader gives the order of exposure, then id.

## 3. How often `fn` is asked

Once per metric, slice and treatment arm; with all arms at once, once per metric and slice. Never for an arm without units, never in a slice without control, never in one where control stands alone (`rc:399-441`; ran: `directed.only_control_present`). Never a second time because of a level: the answer is the same whatever the plan. Today's order of calls is view, metric, day, statistic (ran: `state.call_order`); no result should rest on it.

**Randomness and state** are the function's own. The package draws nothing and seeds nothing. A generator made inside `fn` from a fixed seed gives the same answer for the same rows; one made outside goes on from call to call, so a second run differs (ran: `random.seeded_statistic`, `state.reused_instance`).

## 4. From answer to row

An answer holds any of `estimate`, `p_value`, `lower`, `upper`, `confidence`, and `reason`; new, also `control` and `treatment`, what the statistic is in each arm. A number is any real number, NumPy's and fractions included; not a boolean, text or `Decimal` (`cmp:34-51`). These steps are taken in order and the first that applies ends them (`cmp:441-541`):

| Step | Condition | Outcome |
|---|---|---|
| 1 | not a mapping, or a name that is none of these | refused |
| 2 | `reason` is given and is not text, or is empty | refused |
| 3 | a number has the wrong type | refused |
| 4 | any number is NaN or infinite, whichever it is | the row has no number at all, reason `non_finite_result` |
| 5 | neither `estimate` nor `p_value`, and no reason (today: any answer that is not "unavailable") | refused |
| 6 | `p_value` outside `[0, 1]`; both ends are allowed | refused |
| 7 | some of `lower`, `upper`, `confidence` without the others | refused |
| 8 | `lower > upper` | refused |
| 9 | `confidence` outside `(0, 1)`; neither end is allowed, so 95 for 95% is refused | refused |
| 10 | not `lower <= estimate <= upper`, when there is an estimate; both ends are allowed | refused |

All comparisons are plain float comparisons without a tolerance (ran at, inside and outside each bound: `options.result_values`, `directed.result_bounds`). Nothing is rounded or recomputed: what `fn` states is what is shown.

With all arms at once, the answer is a mapping from arm label to such an answer, for exactly the treatment arms given; control among them, a missing or an unknown one is refused (`cmp:442`; ran: `refusals.evaluate_output`).

**The row:** metric, treatment arm, day; `n_control`, `n_treatment`, the units whose values were given; the five numbers as stated; the reason. In the new package it is on `scale="own"`, no lift or difference being claimed; `control` and `treatment` hold what the answer states for the arms, else nothing, as today: an average of the column beside a difference in shares misleads; `finding` is `reported`.

## 5. Rows without an answer

| Condition | Today | Here | Numbers left |
|---|---|---|---|
| control has no unit in the slice | `empty_control` on every treatment | `no_units`, or `no_values` when it has units and none a value | both counts |
| the treatment has no unit there | `empty_arm` | the same two words | both counts |
| a number is NaN or infinite | `non_finite_result` | `not_finite`, unless the answer gives its own reason | both counts |
| `fn` says why it has none | `author_unavailable`, its text in `detail` | its text in `reason` | both counts |
| the answer has no interval, or no estimate | none | `not_stated`, unless it gives a reason; a missing p-value or arm value beside an interval needs none | all given |
| the slice cannot be served (`segment_view`, `not_built`, `windowed_metric`, `triggered_population`, `grain_not_requested`; `rc:254-271`) | a row without counts | no such row: served, or the call is refused | |

The other rows of a call stand.

## 6. Refusals

"Validity" protects a statistical claim, "input" a readable request.

| Condition | Today's code | Kind | Ran in |
|---|---|---|---|
| the request is no mapping, names no metric, or holds something that is no comparison | `comparison.request_invalid` | input | `refusals.request_shape`, `refusals.metric_selection` |
| a design that is not randomized by unit: switchback, clusters, observational, encouragement (`rc:105-121`) | `comparison.design_unsupported` | validity: independent units assigned at random are what a two-sample function assumes | `refusals.design`, `directed.panel_nonrandomized` |
| ratio, quantile, retention, a capped metric (`rc:122-131`) | `comparison.metric_unsupported` | input: there is no single number per unit, or not the one declared | `refusals.metric_kind` |
| a sequential plan or a capture (`rc:143-151`) | `comparison.sequential_unsupported` | validity: a p-value for one look does not hold for many | `refusals.sequential` |
| sums per arm instead of units | `evidence.unit_rows_unavailable` | input | `refusals.source` |
| no selected view can be served | `comparison.no_runnable_view` | input | `refusals.no_runnable_view` |
| `fn` raises | `comparison.evaluate_failed`, the error chained; an error of the package's own class passes through | input | `refusals.evaluate_raises`, `directed.coded_error_item` |
| the answer fails a step of §4 | `comparison.result_invalid` | input | `options.result_values`, `refusals.evaluate_output` |

With two faults the order is: request, design, metric kind, sequential plan, source, view (ran: `refusals.precedence`); all come before data is read, the last two rows after. One refusal ends the call, also for the metrics that were fine.

In the new package a metric kind cannot be asked for (`incr.custom` names a column), so four codes are left: `unsupported` for designs, looks and summaries, `invalid_option` for a `fn` that is no function, `duplicate_metric_name`, and `unusable_statistic` for the last two rows. The refusal says which arm, segment and day; it carries the class of the user's error, never its message, which may quote data.

## 7. Family and decision

Today a statistic of one's own never enters a family, never moves a level and never changes a decision; its rows say `exploratory_unadjusted`, whatever they hold (ran: `combo.decisions`, `directed.warehouse_decisions`, `guide.adjust_total_rows`). No flag, side or status is drawn from its p-value. That is kept: it takes no `role`, `better` or margin.

**What it would have to state to be selected or decide.** The plan asks of every cell more than one answer can give:

| The plan needs | Because | An answer has it? |
|---|---|---|
| the counts | an arm without units is no hypothesis | the package counts them |
| a p-value with `P(p <= u) <= u` at *every* `u`, not only at 0.05 | a family of m compares it at levels down to `fdr / m` | unknown: an asymptotic p-value is often wrong that far out |
| the interval again at the level left after selection | a selected row's interval allows for the selection | no: it has one, at its own confidence |
| the test against a margin, one-sided | a guardrail is tested for being no worse | no |
| which side of the null it lies on, and which side is good | a verdict needs a direction. 0.5 is "no effect" for Mann-Whitney, 0 for a difference | no: the null is not stated |

So it would have to be a function of level, side and null; or an estimate with its standard error and reference distribution on `lift` or `diff`, which the package turns into all of these. The second is a metric kind, not a statistic of one's own. Neither exists today, and neither is built.

**By hand.** p-values of one call can be corrected by the user, over a family fixed in advance: Benjamini and Hochberg (1995), JRSS B 57:289, step up over the sorted p-values, `p_(k) <= k q / m` (guide: `scipy.stats.false_discovery_control`). Rows of days are not valid under repeated looks, corrected or not.

## 8. Numerical care

- The counts are exact; the p-value 0, and the smallest number above it, are kept as given.
- The package's own arithmetic is the sum of a unit's days (days §11), and nothing else.
- The saved statistics come from SciPy 1.18.1 and NumPy 2.5.4: their last digits are those libraries', not the package's.

## 9. Result fields

| Today's column | Here |
|---|---|
| `metric`, `comparison` | `metric`: one name for both |
| `ds`, `view` | `date`; the call's `trend` |
| `control`, `treatment` | `control_arm`, `arm` |
| `n_control`, `n_treatment`, `p_value` | the same |
| `estimate`, `lower`, `upper`, `level` | `effect`, `effect_lower`, `effect_upper`, `confidence`, on `scale="own"` |
| `unavailable_reason`, `detail` | `reason` |
| `segment` (the names of the columns, on rows without numbers) | `segment`: the value, on rows with numbers |
| `population`, `view_hash` | none: a call has one population and one reading |
| `multiplicity_status`, `notes` (constants) | `finding`: `reported`, or `monitoring` on a day |

## 10. Not as today

| Here | Today |
|---|---|
| **by segment** the function is asked for each segment's own units | rows without numbers, or a refusal; the capability page calls it unfinished |
| days that are numbers or labels, and a window of days on a dataframe, are served | refused |
| a 0/1 column by days is summed like any other: write `treatment > 0` in `fn` for "ever". It is not checked for other values | a declared conversion, refused above 1 |
| unit ids and arms as the table has them (arms as text) | ids as text |
| all arms at once: a dict of arrays, `polars.DataFrame(units)` or `pandas.DataFrame(units)` makes a frame of it | a Narwhals frame over pyarrow |
| any error of `fn` is refused in one way | an error of the package's class passes unchanged |
| the arms' values, when the answer states them; `not_stated` | not shown |
| a key that is none of an answer's is refused by its name | the constructor's `TypeError`, as `comparison.evaluate_failed` |
| an empty or blank name or reason is refused | a blank one is accepted |

**Not carried, with the route**

- Saving a result that holds a function: `result.to_frame()` and the dataframe's own writer; or a call without the statistic, saved. Lost: one file for both.
- `grains`; the order in which functions are asked; class instances with state (a method such as `test.compare` is a function too).
- `ComparisonResults`, its `repr`, equality and hash: the rows are rows of the one result.
