# One experiment on one page: the method

`incr.dashboard` puts one experiment in front of a reader. It has no estimator and draws nothing at random: every number on the page is one that `incr.analyze`, `incr.health`, `incr.heterogeneity` or `incr.overlap.scan` gives. The code is in `increment/dashboard/`. Differences from 0.1 are in [differences](../../differences.md#the-dashboard).

## 1. The tabs

| Tab | Shows | Built from |
|---|---|---|
| Readout | the primary effect and whether the plan passes; the table of effects, one row per metric (a click opens its evidence, `panel.py`); *About this experiment*: the plan, the planned shares, `about=`, the cautions | the whole result, `incr.analyze(data, spec)` |
| Explore | effects by segment (`by=`), over time (`trend=`), interactions (`interactions=`) | `incr.analyze` with `by=` and with `trend=`; `incr.overlap.scan` |
| Health | arm sizes against the plan, shares by day, the other checks | `result.sample_ratio`, `incr.health.by_day`, `incr.health.check` |
| Report | the whole experiment on one sheet to print, with the CSV of every column | the whole result |

A click on a metric opens its panel. It begins with the metric's `description`, and a line with the options that change the number: band, days, floor, cap, missing, covariates. Without a description that line also says what is measured, from the columns.

The tabs keep their order. `parts=` names the ones to show. `by=`, `trend=` and `interactions=` need `explore` among them, or they are refused. `trend=` shows cumulative and daily days, and completed ones when they count other units than the cumulative, unless you name them; `trend=[]` asks for no days, and the page says why.

## 2. Inputs and refusals

`data` and `spec` are those of `incr.analyze`. In place of them, one result or a list of results: a look, or one loaded from a file. Results given together must share the arm, the control and the metrics, and no two may have the same `by` and `trend`.

| Condition | Refusal |
|---|---|
| a result together with `spec=`, `by=` or `trend=` | `conflicting_option` |
| two results with the same `by` and `trend`; results of different experiments | `invalid_option` on `data` |
| `symbols` names a metric that is not on the page | `invalid_option` on `symbols` |
| a word in `parts` that is no tab | `invalid_option` on `parts` |
| `by=`, `trend=` or `interactions=` when `parts=` leaves `explore` out | `conflicting_option` on `parts` |
| `interactions=` is no scan of this page's experiment (`experiment=`) | `invalid_option` on `interactions` |
| the parts named have nothing to show | refused, with the route |

Whatever the first call refuses is the page's own refusal. Any other view that is refused is listed with its reason and route, and the rest stand: in the About block, or under Explore and Health on a page without the Readout. A page of the Report alone does not list them: its sheet says only what changes how the table is read.

## 3. What a reader is told

- **The verdict.** The result's decision, from `decision.arms` with several arms; the header says how many arms pass (`hero.py`).
- **Each row's words.** Every sentence behind a finding or a reason comes from `words.py`, so a reader and `incr.explain` see the same text.
- **Missing numbers.** A row that cannot be estimated keeps its place, with its reason in words.
- **Looks.** The About block says for how many looks the results hold, and how secondaries were selected; the days are marked "For watching only".
- **Segments.** Each card by segment says that it is exploratory and how its results allow for the number of segments, from `Spec.segment_rule`.
- **Doubts.** The header, which every tab has, names arm sizes that do not fit and the checks to look into. The result's notes stand on Health, and Readout links to them; without Health they stand in its About block.

## 4. Drawings

Effects are drawn with `coeftable` (`tables.py`): a line at 0, a dashed line at the margin when there is one, lines over days (`series.py`). The page's colours are the variables at the top of its style; `css=` is added after them.

- **A finding is said once.** The bar's colour says it, and its label for a pointer or a screen reader. No column repeats it; a row without a bar on the shared axis says it in words.
- **A line has one scale.** A day whose effect is on another scale than the metric's other days counts as a day without a value.
- **Colours.** The tables are drawn in the light colours, and the page puts its variables in their place (`tables._swap`), so that the dark page needs no second drawing.
- **Controls only choose.** Everything is in the file from the start. `main[data-state]` holds pairs such as `tab:explore view:series`; a control sets those in its `data-set`, and a block shows when all in its `data-when` hold. `shell._settled` hides the others at first, so the page reads without its script.

## 5. CSV and file

- Explore: one CSV link per table by segment and per chart by day, with its rows.
- Report: the whole experiment with every column at full detail, unrounded.
- Health: no CSV.
- Text that a spreadsheet would run as a formula gets an apostrophe before it (`layout.py`).

The file is one HTML file, fetching nothing. In a notebook, `show` gives the same page in a frame of its own with the notebook's style kept apart.

## 6. Not carried

See [differences: the dashboard](../../differences.md#the-dashboard) and [section 3](../../differences.md#3-not-carried-over).
