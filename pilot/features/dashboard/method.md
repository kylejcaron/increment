# One experiment on one page: the method

What today's `increment.dashboard` (tag `answer-key-2026-12-25`) puts in front of a reader, and what the new `incr.dashboard` puts there in its place. A dashboard has no estimator and draws nothing at random: every number on it belongs to the unit that made it (plain comparison, segments, days, sample ratio, heterogeneity). So this note has the views, the rules that choose words and drawings, the refusals, and what is not carried.

**File keys**, under `increment/`: `dat` dashboard/_data.py · `htm` dashboard/_html.py · `fmt` dashboard/_format.py · `app` dashboard/_app.py · `nat` query/_native_dashboard.py · `tab` tables.py · `dis` _display.py · `fam` estimation/exploratory_family.py. "Ran" names a saved call of `pilot/cases/dashboard_old.json.xz`.

**Words.** ends: the lower and upper number of an interval. null: the effect a row is tested against, 0 or a margin with its sign. A day's row: one metric, one treatment arm, one day.

**Where the documents and the code disagree**

| Document says | Code does | Evidence |
|---|---|---|
| An adopted artifact is refused with `dashboard.unsupported_experiment` (the capability table) | With a primary declared it raises `evidence.operation_unavailable` | ran: `ingress.unit_day_artifact` |
| A wrong treatment label is refused as `dashboard.invalid_config` | With an allocation declared, `estimation.diagnostics.expected_keys_do` comes first | ran: `refuse.config_against_experiment` |
| A mean without an estimate loses its own row only | So does a mean. A quantile secondary whose median cannot be estimated refuses the whole preparation | ran: `missing.quantile_at_zero` |

**Behaviour that looks like a defect** (section 7 says what becomes of each)

1. Two segments of a metric with the same finding can show ends at different levels: the page has the segments once corrected as declared (view "segments") and once in a family of the page's own ("Overview"), with different ends for the same cell (ran: `rich.page`).
2. A page can state the arm sizes against shares the experiment did not declare: `expected_allocation` is a second place for the plan (ran: `option.allocation_differs_from_design`).
3. The exploratory family counts metrics nobody asked for: every saved metric the files offer (ran: `rich.snapshot`, 25 members).
4. Values above 2**53 lose their last unit (ran: `edge.integers_above_2_53`).
5. Uncoded errors for a weight of `10**400`, a title that is not text, `exploratory_metrics=None`, a breakout that is no pair (ran: `refuse.argument_types`, `refuse.config`).
6. After a refused change of the added metrics, the old refusal stays on the widget (ran: `state.added_metrics`).

## 1. What goes in

| | Today | New |
|---|---|---|
| Data | an experiment and reader from definitions, two arms, randomized, one primary (`dat:1001`, `dat:1031`, `dat:1110`) | whatever `incr.analyze` takes, and its `Spec`; any number of arms and primaries, any design; in place of data one `Result` or several |
| Settings | `DashboardConfig`: allocation, title, source label, provenance, metric units, theme, added metrics | `by=`, `trend=`, `title=`, `symbols=`, `about=`, `css=` |
| Reading | one pinned read holds every view | a table in memory does not change; a warehouse is summed in one query for the whole, the segments and the cumulative days, and read again for the rows of single days and for what no sum answers |

Results given together must agree on arm, control and on each metric they share, and no two may have the same `by` and `trend`.

## 2. The views, and the call each comes from

| View | Rows | Call |
|---|---|---|
| Answer | the decision; the primary rows; guardrails whose finding is not `no_worse` | `incr.analyze(data, spec)` without `by` and `trend` |
| Results | every row, by role: primary, guardrail, secondary, none | the same |
| Segments, for each column | under "all units", a row per segment | `incr.analyze(..., by=column)`; `incr.heterogeneity.test` for whether they differ |
| Over time | a drawing per metric (and estimand, and segment when the result has both), a line per arm | `incr.analyze(..., trend=)`: the spec's trend, else each of `trend=`, which is cumulative and daily unless given |
| Data checks | arm sizes and their test; shares by day; other checks | `result.sample_ratio`, `incr.health.by_day`, `incr.health.check` |
| About | declarations, where the result came from, and views the page lacks, each with its reason and route | the spec, `result.provenance`, the refusals |

- The first call must succeed; its refusal is the page's. Any other view that is refused is listed under About with the refusal's own reason and route, and the rest stand. Today a refused view shows its code in place (`app:128`).
- When some metrics have no rows by segment or by day (a quantile; a return within a band, on a single day), each metric is asked alone, those refused are named, and the others are asked together again, so that their levels and family are those of one call. Today asks each alone, with the same aim (`dat:1469`).
- How segments are corrected is left out of the call for days: it says nothing of rows for all units, and `"fdr"` is refused by day.
- A spec that holds a quantile cannot name `by` or `trend`. The page's own `by=` and `trend=` can: it asks metric by metric and lists those without rows.
- Segments of all metrics of one column are one family under the plan's rule for segments. There is no family over several columns, and none over added metrics.

## 3. The words for a row

Today `tab:1401`; new from `row.finding`, which the plan gives (decisions note).

| Today's label | Tone | New label | `finding` |
|---|---|---|---|
| Improvement detected | favorable | Better | `better` |
| Decline detected | unfavorable | Worse | `worse` |
| Difference detected | detected | Higher, Lower | `higher`, `lower` |
| Guardrail passed | favorable | Within margin | `no_worse` |
| Above threshold, Below threshold (a margin on another role) | either | Within margin; Inconclusive | `no_worse`; `inconclusive` |
| Inconclusive | grey | Inconclusive | `inconclusive` |
| Unavailable | grey | Unavailable | `unavailable` |

**The whole interval on the bad side** (`htm:2273`). Said whatever the test concluded, because a one-sided test for no loss cannot say it. With `better="higher"`: upper end < null; with `"lower"`: lower end > null. The null is the margin on the row's scale for a metric that has one, else 0. An end that is missing says nothing. Such a row is coloured as harm and, unless its finding is already `worse`, told in words. Today says nothing for a ratio with a negative control; the new row has no lift there and is judged on the difference.

**An inconclusive row** reads, in this order of tests: "beyond the margin" or "on the bad side"; with a margin, "not shown to stay within its margin"; not selected although its own ends leave out 0, "a difference on its own, but not among the *m* results judged together" (*m* = `family_size`); selected although they do not, "selected, but it could be no change"; else "could be no change, or anything in the interval".

**The verdict line**

| Verdict | Line | Coloured as harm when |
|---|---|---|
| `pass` | passes the plan | never |
| `block` | does not pass the plan (a look: "yet") | a reason other than `primary_inconclusive` or `guardrail_inconclusive`, or a row wholly on the bad side |
| `not_evaluated` | the plan gives no decision | never |
| no metric is primary | shows results and no decision | never |

With several treatment arms the line stands for each, from `decision.arms`: those that pass first, arms with the same verdict and reasons together, and after them the experiment's own, which passes only when every arm does. Arms that pass are not ranked, for no test compared them.

Beneath each line one sentence for each of its `reasons`. Every sentence behind a code comes from `incr.explain`, the one place that has them.

## 4. Numbers as text

With *x* the number and |x| its size:

| Number | Written | Today |
|---|---|---|
| Lift | 100·x to one decimal and `%`, with its sign | the same (`fmt` `headline_number`) |
| Rate of an arm | 100·x to one decimal and `%` | the same |
| Difference of two rates | 100·x to two decimals and `pp` | four digits of the fraction itself |
| A metric with a currency sign | sign, symbol, two decimals | the same for `USD` |
| Any other | four significant digits, thousands apart from 1,000 on; a word after it if a symbol is given | the same |
| Something that would round to nothing | two significant digits in place of the fixed decimals | reads `+0.0%` |
| Sizes from 1e15 on, and below 1e-4 where digits are significant | three digits and a power of ten | |
| Confidence | 100·level, two decimals, trailing zeros dropped; more decimals until it no longer reads 0% or 100% | the same (`dis:98`) |
| Nothing | a dash, and the reason on the row | `N/A` and the reason |

An interval with one end is "at least *a*" or "at most *b*"; an end is never drawn or written as a number when it is open.

A confidence is the one of the row's own interval. Today shows for a one-sided guardrail the single end it was tested on, at 1 − α (95%); the new row shows both ends at 1 − 2α (90%), as `incr.analyze` does everywhere, and the page says that the end on the tested side is what the test rests on.

## 5. The drawings

**An interval beside its row.** Lifts of a table share one axis; a difference has an axis per metric. A line at 0, a dashed one at the null when that is a margin. An open end, and one beyond the axis, ends in an arrow.

**Lines over days** (`htm:3179`, `htm:3267`). Dates and numbers lie at their distance, labels at equal steps. A day without a value breaks the line. Bands are the ends of the row of that day; for the arms' values, the ends the days unit gives. Where the drawn days mix lifts and differences, the scale most of them have is drawn and the rest are in the table.

**The upright axis** holds all values and ends but the wild ones, by Tukey's fences (`fmt:531`; Tukey, *Exploratory Data Analysis*, 1977): with quartiles Q1 and Q3 of all values and ends (inclusive method), one outside [Q1 − 1.5(Q3 − Q1), Q3 + 1.5(Q3 − Q1)] does not stretch it. Fewer than four numbers, or Q1 = Q3: nothing is left out. 0 and the margin are always inside. 8% of the range is added on each side. Numbers beyond the edge are cut there, counted under the drawing, and in its table. 1.5 is Tukey's constant; it leaves out 0.7% of Normal values.

**Its ticks** are the multiples, inside the axis, of the smallest step 1, 2, 2.5, 5 or 10 times a power of ten that gives at most four steps.

**Shares by day** (`htm:1427`). Units so far of an arm over units so far of all, planned share dashed. Band today: Wilson's 95% interval of that day's share, with z = 1.96, n the units so far and p the share: centre (p + z²/2n)/(1 + z²/n), half width z·√(p(1−p)/n + z²/4n²)/(1 + z²/n). Band here: the Beta(1 + n_arm, 1 + the others) interval of `incr.health.by_day`, at the plan's `alpha`. Neither is corrected for many looks, and both pages say so.

## 6. Cautions and what a reader must be told

| Said | When |
|---|---|
| the arm sizes do not fit: find out why before reading | `sample_ratio.finding` is `mismatch`: in the answer and in the checks |
| a check found something to look into, by name, in the answer | any other check of `incr.health.check` is `mismatch` or `warning` (units without an arm, units in two arms, arm sizes among triggered users, days not certified) |
| the arm sizes were not checked, and why | `unavailable`, with its reason |
| each of `result.notes` | always, under its own view; the answer links to them |
| results hold for one look, or at every look, or at every look for many units | no plan of looks; `exact`; `asymptotic` |
| at most *fdr* of the secondaries called different are expected false; this assumes independence or that they move together (Benjamini and Hochberg 1995; Benjamini and Yekutieli 2001) | secondaries were selected together |
| segments are leads, not findings; how they were judged | always, by the rule `spec.segment_rule` |
| few or noisy segments hide a difference | the test between segments is inconclusive |
| nothing is concluded from a day | always, over the days |
| a guardrail within its margin is no gain; inconclusive is no proof of no effect; unavailable is not zero | where the row occurs |

A number that is missing is a dash with the row's reason in words. It is empty in the CSV, never 0.

**CSV.** Each view's rows with every column of full detail, unrounded, plus the shares by day. Text that a spreadsheet would run (its first character after blanks is `=`, `+`, `-` or `@`, or it begins with a tab or a carriage return) gets an apostrophe before it (`dat:529`).

**The file.** One file, nothing fetched, at most 2 MB for an ordinary experiment. All text from the user is escaped where it enters the markup. Light and dark follow the system until the box is ticked; paper is light and opens what is folded.

## 7. Refusals

All input hygiene; validity is guarded by the calls behind the views.

| Condition | Class and code here | Today | Ran |
|---|---|---|---|
| whatever `incr.analyze` refuses of the whole | its own | its own, or `dashboard.unsupported_experiment` | ran |
| a result together with `spec=`, `by=` or `trend=` | `InvalidArgument` `conflicting_option` | no such call | ran |
| two results of the same `by` and `trend`; results of different experiments | `InvalidArgument` `invalid_option`, `data` | `dashboard.invalid_view` for another experiment | ran: `explore.other_experiment` |
| `symbols` names a metric that is not on the page, or is not text | `InvalidArgument` `invalid_option`, `symbols` | `dashboard.invalid_config` | ran: `refuse.config` |
| unusable allocation weights | the design's own refusal | `dashboard.invalid_config` (`dat:161`) | ran |
| `trend` holds a word that is no trend | `InvalidArgument` `invalid_option`, `trend` | `dashboard.invalid_view` | ran: `explore.refusals` |
| a look with a view it cannot have | the view is listed as missing | refused at preparation | ran |

With two faults the spec's come first, then the data's, then `symbols`.

What becomes of the defects: 1 and 3 are gone, with one correction for the segments of a column and the metrics the spec names; 2 is gone, the design's allocation is the one checked; 5 and 6 cannot occur; 4 is the core's (values are floats).

## 8. Not carried

| Today | Route | What a user loses |
|---|---|---|
| Theme classes: palettes, type, layout, chart and print sizes | `css=`: the page's colours are the variables at the top of its style | checked colours and sizes; a floor for the size of print |
| Adding saved metrics in a live widget | name them in `metrics` without a role, and make the page again | the picker; one false-discovery family over all breakouts and added metrics |
| A switch between assigned and triggered users | a page for each: `incr.Exposures(...)` with and without `trigger=` | switching inside one file |
| Drawings of segments by day on the standard page | `html(incr.analyze(data, spec.replace(by=, trend=)))` | nothing but the second call |
| `expected_allocation` | `design=incr.Randomized(allocation=...)` | checking the arms against shares other than the plan's |
| Nine functions that draw one section; `dashboard_styles`; `load_explore` | `print(result)`, a page of one result, `to_frame()` | placing one section in a notebook of your own |
| Observed data by arm: sums, events, units left out by kind, cutoff, window | `control`, `treatment`, `n_*`, `successes_*`, notes for windows that are open; `exposures.units()` | the count of events and the three kinds of exclusion side by side |
| Digests, source snapshots, correction groups, evidence records | `result.provenance`; `family_size`, `family_threshold` in full detail | proof that two pages saw the same data |
| The tested end alone for a guardrail, at 95% | the tested side's end is the same number | the label 95% on it |
| A summary warning for ratio cautions at preparation | `result.notes`, on the page | the warning in the log |
| The interactions tab | `incr.overlap` prints its own tables | the drawing, until a view is added |
| Sequential monitoring: the headline of a chain of looks with group data at its checkpoint, and days beside it | `html(look)`; the days without the plan: `html(incr.analyze(data, spec.replace(sequential=None, trend="cumulative")))` | arm values of a look, for a look's rows have none; both on one page |
