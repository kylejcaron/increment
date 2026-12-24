# Result fields and interpretation contracts

Look up exact result fields, missing-value reasons and export behavior here.
For a first readout and an action checklist, use [Reading results](../guides/reading-results.md).

## Output formats

`run(experiment, reader)` returns a `RunResult` with `cells`, `effects` and
`decisions`. Use its renderers to keep checks and qualifications attached.

| Task | API |
|---|---|
| Inspect a run | `print(result)` or `render(result)` |
| Read one view's full collection | `result.readout(view)` |
| Export rows as a dataframe | `result.to_frame()` |
| Exchange portable cells | `result.envelope.to_payload()` or `.to_arrow()` |
| Reopen a saved run | `results_store=` on `run`, then `RunResult.from_handle` |

`print(result)` shows the run ID, program verdict and one line per cell:
metric, arm, segment and day, plus any other differing coordinate (method,
population, estimand or scale). Effects and intervals use six significant
digits, with percentages for relative effects. A retained confidence set
that the interval cannot show keeps its geometry: `set=all values`,
`set=empty`, or `undefined` with its reason. A row retaining a point or
usable set is `available`; otherwise its set-unavailability reason or failure
code is shown. Multiple views get separate headings, at most 20 cells per view.

`readout(view)` returns the original `LiftEstimates`, `BreakoutEstimates`,
`DailyLiftEstimates`, `DailyMetricValues` or `ContrastResults`, including
all row fields and live confidence sets. `model_dump_json()` writes full-row
JSON. Portable envelopes hold versioned cells and run metadata, not raw outcomes.



## Display labels and qualifications

In HTML readout tables, **Additive effect** shows the estimate above smaller,
muted bounds, like **Lift %**, but in the metric's original units. Both the
estimate and its bounds use three significant digits. Small nonzero effects
stay nonzero; large magnitudes may use scientific notation. Unavailable bounds
are labeled, not shown as unbounded. This changes display only: result fields,
dataframes and exported results keep their original values and precision.

HTML readouts use one **Result** column, with matching plot colors. When a
procedure separately selects comparisons, its recorded selection determines the
result; otherwise the comparison's own test does. Fixed-horizon Bonferroni
comparisons use their already-adjusted intervals; they do not require a separate
selection verdict. A comparison not selected remains gray **Inconclusive** even if
its own test rejects. Missing evidence is **Unavailable**, not inconclusive.
Green means a favorable finding and red an adverse finding. Blue means
**Difference detected**: the evidence establishes a difference, but whether it
is favorable is not established. Gray means **Inconclusive** or **Unavailable**,
distinguished by the label.
Breakout and daily rows retain the metric's declared preferred direction,
including when saved and reloaded. Older saved rows without this metadata can
still show a detected difference in blue, but never infer a preference from
the effect's sign.
A one-sided safety guardrail shows **Guardrail passed** when the evidence rules
out its declared unacceptable loss. This can include a small decline within the
allowed margin. Failing that safety test is **Inconclusive**, not proof of harm.
The original test and family verdicts, intervals and qualifications are unchanged.
Tests against a nonzero target use **Above threshold** or **Below threshold**
instead of implying a gain or loss versus control. A confidence set that
establishes a difference but not its direction stays neutral.

For supported fixed-horizon, one-sided guardrails, HTML tables show only the
bound relevant to the safety test. A lower-bound test leaves the upper end open;
an upper-bound test leaves the lower end open. The confidence label describes
that one-sided bound: a stored 90% central interval can supply a 95% one-sided
bound with the same finite endpoint. Already one-sided bounds retain their own
confidence level. When an additive effect has a different confidence level, its
cell states that level separately. Saved estimates and CSV retain the original
intervals; this presentation does not change the test or its result.

The dashboard deliberately omits the **Result** column from its Readout,
Explore, and Report tables. It retains the same plot colors, with result and
test details in the metric inspector and expanded method notes. Its
result-specific caveat markers sit beside the lift instead. Ordinary
`readout_table()` calls retain the column by default.

When a result needs a caveat, its **Result** label carries a numbered marker,
such as **Inconclusive¹**. The corresponding note appears beneath the table;
there is no separate **Qualification** column. Identical full caveats share a
note; different technical details get separate numbers. The markers identify the
applicable rows without repeating their names beneath the table. Each table
numbers its own notes without reusing its multiple-testing markers. Filtering
the input rebuilds both markers and notes for the retained rows.
These notes also survive native `.gt()` rendering, notebook display, and table
header or theme customization. Routine numerical assumptions about the
calculation method do not add a **Result** marker or table footnote. They remain
in the recorded technical evidence. In the dashboard metric inspector, expand
**Advanced calculation record** to see the captured assumption and each
result's identity and input counts, when available. Result-specific caveats,
missing evidence, and calculation failures remain visible.

## Readout and saved runs

`readout()` without a scope is valid only when the run executed one view. With
several views, pass one of the experiment's scopes; omitting it refuses with
`results.readout.scope_required`, and a scope the run did not execute refuses
with `results.readout.scope_unknown`. A result restored by
`RunResult.from_handle` or a pickle keeps its portable cells only, so
`readout()` refuses with `results.readout.not_retained`; its `to_frame()`,
`render` and `readout_table` still read the saved cells.

Portable result cells have a closed set of row kinds. Readers refuse an
unrecognized `row_kind` with `results.cell.schema_unsupported`; they never
guess how to decode a new kind. Add a row kind as an explicit compatible
extension, and older readers continue to refuse it.

## Working example

```python
import polars as pl

import increment
from increment.tables import readout_table

frame = pl.DataFrame(
    {
        "unit": ["c1", "c2", "c3", "c4", "t1", "t2", "t3", "t4"],
        "arm": ["control"] * 4 + ["treatment"] * 4,
        "value": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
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
    metrics={"value": "mean"},
    plan=increment.AnalysisPlan(primary="value"),
)
result = increment.run(experiment, reader)
table = readout_table(result)
summary = result.to_frame(backend="polars", columns=["metric", "group_id", "lift", "lb", "ub"])
compact = result.to_frame(backend="polars", columns="summary")
print(result)
rows = result.readout()
saved_rows = rows.model_dump_json()
```

## Views, rows and decision scope

A table compares rows of one view, so table each view of a several-view run
with `readout_table(result.readout(view))`. A breakout view of one method
gives each segment its own row under each metric, and the segment of units
with no value reads `__null__`, as it does on the rows. A frame of several
views shares their common columns; a column one row type lacks is null on the
other rows.
Every `result.to_frame()` row leads with three scope columns, null only for a
saved cell that records no scope. `scope_view` (string) and `scope_values`
(nullable boolean) are the `view` and `values` of the scope that produced the
row. `scope_key` (string) identifies the view a row came from: every row of one
view shares it. It is `View.hash()` of the row's view without its day,
segment and population, which are row columns (`ds`, `dimension`/
`dimension_value` and `analysis_population`), so a view declared without
`through_day`, `segment` or a `triggered` population has
`scope_key == scope.hash()`. Views that differ in any other scope field get
different keys: a daily lift and an as-of lift on the same day, or two as-of
views that differ only in `completion_policy`, stay distinct, and a restored
result's frame filters to one view on `scope_key`. Views that differ only in a
declared day, segment or population share a key and differ in those row
columns. A `columns` selection keeps all three scope columns, as it keeps
`view_partial`. `columns="summary"` selects the compact preset of each view's
collection, described below, and a frame of several views keeps the union of
their presets. A view whose collection has no preset, `DailyMetricValues` or
`ContrastResults`, refuses with `results.frame.summary_unavailable`.

Only whole-window `run` scopes, including the switchback contrast view, are
evaluated against the registered decision plan. Daily, as-of, breakout,
compliance-only, and exploratory-metric cells remain in the result with their
own roles and have `not_evaluated` verdicts: these are monitoring or exploratory
views, not tests of the whole experiment.
An uptake cell whose sequential compliance policy declares `family=True` keeps
its `not_evaluated` verdict, but it is a member of the secondary family: it
counts toward that family's size and discoveries, and its own verdict does not
make a whole-window family's verdict `not_evaluated`.
Narrowing a run's selected metrics or estimands does not erase its registered
family roster; unselected members remain visible as `not_evaluated`.


## Row types and scales

The family fixes the row type, but the scale of a value is a property of each
row, so check every row before comparing or combining rows. First establish
population, estimand and inference regime; then read the point with its interval
or confidence set, availability reason and selection qualification. The
canonical [Multiplicity](../guides/multiplicity.md) table explains the existing status
literals and guarantees; this guide explains how to interpret those disclosures
on result objects and tables.

| Evidence | Returns | Row type | Scale |
|---|---|---|---|
| Arm comparisons: `from_frame` (summary or panel), `from_unit_day_artifact`, `from_definitions`, `from_moments` | `LiftEstimates` | `LiftEstimate` | Usually relative lift: `0.05` is 5% above control. Read each row's `value_scale`. |
| Switchback: `from_switchback_frame` | `ContrastResults` | `ContrastResult` | Additive difference in the metric's own units. |

A `LiftEstimate` can be absolute. An encouragement design's additive LATE row
and an observational metric reported with `run(value_scale={metric: "absolute"})`
carry `r.value_scale == "absolute"`, and then `r.lift.value` and its interval are
in the metric's own units. An encouragement design can also emit a relative LATE
sibling with the same estimand, so a LATE does not imply a scale. Check
`r.value_scale` (and `r.estimand`) on every row, and never compare a relative lift
with an additive value numerically.
`LiftEstimates.to_frame` and the readout rows have a `value_scale` column.
`ContrastResults.to_frame` does not, because every contrast is additive; only
the readout adapter below adds `value_scale="absolute"` to contrast rows.

The `readout_table` coeftable keeps per-row estimate evidence compact:
decision-scope completeness, partial-view state, integrity, availability,
multiplicity, and advisories appear as source-attributed qualification bullets
in the header. Source identifiers are abbreviated there; the full identifiers
remain in result objects and evidence columns. Each effect row includes a
compact interval-interpretation label; the full restrained explanation remains
in the collection `repr`. Failure rows keep the registered failure explanation
in a `Failure` column and their full structured context on the result object.

Scoped result collections also carry qualifications in their default
`repr`: metric results lead, followed by relevant integrity and scope
qualifications, availability, multiplicity, advisories, and row qualifications.
A failed integrity check remains visible beside the results, and
`not_rejected` means no detected mismatch, not proof of valid randomization.
The collection display includes retained scope even when filtering leaves no
visible rows.

## Source consistency and persistence

Scope coherence is recorded on each scoped row as `coherence` and
`effective_modes`. `run` reads every view with the `coherence` you pass, else
the experiment's saved value, else `"captured"`: a
captured request asks built-in streams to pin evidence and refuses if the
warehouse cannot create the required TEMP snapshot.
Choose `coherence="live"` when snapshot materialization is unavailable (for
example, when the database role lacks TEMP privileges); live results are
qualified as live and lose the guarantee that separate reads observe one common
source state.

Artifact-backed analyses use immutable data and are always effectively captured,
regardless of the requested `coherence` value.

The effective per-stream mode map shows what actually happened. `live` means
no common pinned snapshot is guaranteed, so separate reads may observe
different source states. `provider` means a custom evidence provider owns the
read semantics; the kernel does not guarantee that it pins a snapshot. Treat
`provider` as a qualification, not as a synonym for `captured`. The result
representation and table header identify live or provider-owned results, and
flattened outputs retain both the requested coherence and the effective
per-stream modes.

Pass a `ResultsStore` to `run(experiment, reader, results_store=store)` to
persist the completed result cells without changing the returned result. The
saved run's identity is `result.run`; use
`store.open_run(result.run.experiment_id, result.run.analysis_spec_hash, result.run.run_id)`
to pin the saved cells and metadata. Persistence is opt-in; calls without
`results_store` remain in-memory only.

## Tests, direction and interval interpretation

Interpretation separates the tested-null outcome from effect direction.
An interval containing the tested null is inconclusive, not evidence of no
effect. Excluding a nonzero margin can meet that test without establishing an
increase or decrease: direction is stated only when the interval also excludes
zero on the result's own axis. One case reads otherwise: a prospectively
bounded switchback contrast (`switchback_unit_variance_envelope`) rejects on
its p-value, and its displayed interval is rounded outward, so it can reject
while that interval still includes the tested null. Its interpretation then
says it rejects the null (or zero) and that the displayed interval is rounded
outward and still includes it, never that the interval excludes it, and its
table label ends with "(displayed interval rounded outward)". Its direction
comes from the side its evidence rejects on (`residual_side`): an increase
when it rejects above a null at or above zero, a decrease when it rejects
below a null at or below zero, and otherwise as the interval shows.
The Result label and its color follow that recorded test direction, even when
the displayed bounds touch the threshold.
Absolute-native estimates and contrasts use additive intervals; relative rows
with an absolute margin use their retained additive interval; sequential ratio
bounds are interpreted after conversion to
lift coordinates. `r.abs_reference_kind` names how that additive interval was
cut: Welch `"t"` or `"normal"`, or, on an exact conversion row
(`reference_kind="binomial"`), `"score"`, the score interval for the difference
of conversion rates, whose score test also decides an absolute margin there.
Daily arm means are values, not treatment/control contrasts.
Secondary selection status is shown separately from interval evidence; neither
is a ship/no-ship verdict.

## Flattened evidence and unavailable cells

`to_frame()` on scoped collections and `estimates_to_readout()` retain portable
scalar and canonical-JSON evidence columns, including comparison identity,
`analysis_population`, `source_snapshot_id`, `coherence`, `effective_modes`,
integrity status/code/context,
required/available/hidden counts, unavailable identities and reasons,
advisory codes/messages/context, posterior-unavailability reasons, and
multiplicity family status. Nested disclosures are canonical JSON strings;
numeric nulls remain numeric nulls. These fields retain source and population
attribution across flattened and concatenated results.

`readout_table(collection)` and `readout_table(result)` retain collection or run
qualifications in their header. The zero-visible-row view is a deliberate
exception to tables' usual reliance on displayed row qualifications: it still
renders retained scope and integrity for a scoped collection, and its
`to_frame()` keeps the qualification columns with no rows. Row-only empty input
reports that scope and integrity are unknown, as does a run whose metric
selection was empty: that run has no retained scope, its `to_frame()` has only
the scope and row columns, including after a pickle round trip, and it cannot be
saved. Export the collection's JSON (`model_dump_json()`) when you need to
preserve the empty view's complete scope evidence; a zero-row frame/table has no
row on which to store attribution.

`render(result)` prints one line per cell, labelled as `print(result)` labels
it: metric, arm, segment and day, plus each coordinate that differs between the
rendered cells. The line gives the effect and interval at six significant
digits (percent for relative effects) and the cell's status; an unavailable
cell also gives its failure code and the reason it failed. The qualifications
follow the cells. A line marked `Warning:` weakens the claim the cells support:
a disclosed code (an unavailable cell's failure, an integrity status other than
`not_rejected`, an advisory or a partial view), live or provider-owned evidence,
a failed integrity check, or an incomplete decision scope or population roster.
The other qualifications, such as a captured snapshot, the comparison and the
multiplicity family, print without the mark.

Breakout, daily and as-of cells, and CATE, targeting and sensitivity report
cells, follow the same status rule as whole-window cells. A cell is
`available` when its row carries usable inference evidence: a point (for a
report, the estimate it retains, such as a CATE's average effect), a
confidence set (including an exact conversion row whose control arm has zero
events) or additive bounds. Otherwise it is `unavailable` with the
row's own code and reason, such as `few_units` for a segment too small to
estimate or `nonpositive_mean` for a day whose arm mean is not positive. A
daily or as-of lift view has a row for every treatment arm on every day,
including each arm the design's allocation declares: an arm with no units on a
day is an unavailable row with `no_treatment_arm`, counted among the view's
required cells, not a missing row.

## Row representations and raw-outcome sets

Ordinary `str(row)` and `repr(row)` use the same compact semantic display for
arm, breakout, daily, and additive contrast rows. `LiftEstimate` displays
relative point estimates and finite interval endpoints as percentages (with a
closed finite end and an open infinite end); absolute-scale points and
intervals stay in the metric's original units. The representation reads only
stored fields and never recalculates inference. A missing point is not
necessarily a failed cell: a point-unavailable result can retain an unbounded
or disconnected confidence set, whose geometry remains visible in the display.
For a coded cell failure only, `row.reason` returns the persisted
`failure_context["reason"]` when present, or the failure code otherwise. It is
derived from the failure fields and is not persisted; other unavailable
sampling, posterior, point, and interval reasons remain on their own fields.

The registered `run()` result keeps live percentile-winsorized estimates and
confidence-set geometry available for display, while its portable cells
intentionally omit raw-outcome inference state. Sampling decisions remain
unavailable for these experimental estimates. Saving or serializing such a
live result refuses rather than dropping the set or exposing its raw outcomes;
`result.readout().model_dump_json()` writes the full-row JSON, including the
confidence set and the raw outcomes it depends on, when that is required.

## Assigned and triggered populations

Each view reads one population, declared by its view constructor; for example,
`View.daily(population="triggered")`. The default is `"assigned"`. To read a
triggered experiment's assigned and triggered results together, declare one
view per population; a view never pools the two.
Under a registered sequential plan each population reads its own retained chain of the
captured checkpoint; a triggered row never borrows an assigned checkpoint, and a process
committed without a triggered chain keeps an unavailable row with its refusal code and reason.

Daily and as-of `DailyLiftEstimate` rows have a compact representation for
ordinary printing: identity/date, estimate and interval geometry, scale,
inference/status, and any unavailable reason. Sequential bounds are labeled
as ratios; exact checkpoint and certificate state remains available through
`row.sequential_result` when explicitly inspected.

## What to read

### How big is the effect?

`r.lift.value`

`r.lift` is `None` when no finite point exists.

### How uncertain is it?

`r.lift.lb`, `r.lift.ub`, `r.lift.level`

An endpoint is `None` on the side named by `r.lift.open_side`. Both are `None` when relative inference is unavailable.

### Where is the interval when `r.lift` is `None`?

`r.binomial_set`, `r.relative_confidence_set`, `r.confidence_set`, `r.sequential_result.bounds`; the additive `r.abs_lb`, `r.abs_ub`

The set that owns the row's interval, if the row has one. A `None` upper bound on a binomial set means unbounded. Some rows have no relative set at all; see below.

### Is it significant?

`r.stat_sig()`

Tri-state: `True` meets the row's decision rule, `False` does not, and `None` has no usable sampling evidence. Honors one-sided tests, nonzero nulls, and the row's own inference. A [low-reliability](#small-segments-are-flagged-not-withheld) row decides the same way. `None` when the row has no usable sampling evidence (a failed cell, or `r.sampling_available` False, as for a percentile-winsorized primary), matching the readout frame's `stat_sig`; never read `None` as a non-rejection. `BreakoutEstimate` and `DailyLiftEstimate` rows carry the same `stat_sig()` and `p_value()`.

### Was it selected within a family?

`r.role`, `r.discovery`, `r.family_procedure`, `r.family_q`

See [Multiplicity](../guides/multiplicity.md).

### Why is something missing?

`r.relative_unavailable_reason`, `r.relative_confidence_set.point_unavailable_reason`, `r.confidence_set.relative` endpoint `status` and `reason`, `r.sequential_result.point_reason`

The exact persisted reason.

### Which inference regime?

`r.inference`

`"fixed"` is a single-look interval. `"always_valid"` has a finite-sample anytime-valid guarantee; `"asymptotic_mean"` supports repeated monitoring only under its asymptotic assumptions, without a finite-start guarantee. See [Sequential inference](../guides/sequential-inference.md).

### What kind of metric is this?

`r.metric_type`

The declared `Metric.type` (`mean`, `conversion`, `retention`, `ratio`, `total`, `active`, `quantile`), carried by every readout row type: `LiftEstimate`, `BreakoutEstimate`, `DailyLiftEstimate`, `DailyMetricValue` and `ContrastResult`. `None` when unknown: rows from the low-level estimators, the design-level compliance row, or results saved before the field existed.

For a `ContrastResult` row `c`, read `c.estimate.value`, `c.estimate.lb`,
`c.estimate.ub`, `c.null_abs`, and `c.alternative`. All are additive.

Scoped readouts carry a `source_snapshot_id` identifying the canonical request,
pinned source evidence, and source identity. Ordinary moment evidence filters
floating aggregate values from snapshot components, so harmless reduction-order
differences do not change those components. A multicovariate linear readout
fitted from unit rows identifies those rows. One fitted in a warehouse or from
retained categorical cells uses raw moment-row fingerprints instead, which can
differ when numerically equivalent aggregate moments differ in low bits.
Counts, categorical evidence, request, methods, populations, and other declared
identity inputs remain part of the snapshot, as do reason codes and their
structured context. Rendered messages and notes are not, so rewording one leaves
the snapshot unchanged; the same holds for a health report's checks. A saved
result retains the identity it was created with.

The separate `source_content_digest` records exact canonical estimation inputs
as provenance. A dataframe readout sums its rows exactly, so the same rows give
the same `source_snapshot_id` and `source_content_digest` in any row order and
with pandas, polars or pyarrow. The digest does not round moment values or
promise equality across constructors; warehouse and moments-cube aggregates can
differ in low bits across engines. Compare estimates and intervals using the
numerical tolerance appropriate to the quantity, not by comparing fingerprints.

## Integrity and posterior status

| Integrity status | Meaning |
|---|---|
| `failed` | A mismatch was detected; do not let a favorable effect hide it. |
| `not_rejected` | No mismatch was detected; this does not prove valid randomization. |
| `not_checked_missing_declaration` | The assignment law was not declared, so it could not be checked. |
| `not_checked_missing_counts` | Required assignment counts were unavailable. |
| `unsupported_assignment` | This source or design cannot evaluate the declared assignment law. |
| `not_applicable` | The check does not apply to this source/design/population; it is not a pass. |

Standalone tables and dashboards keep unsupported or unchecked assignment
checks visible outside expandable evidence. Missing checks on triggered
counts alone are not repeated as assignment warnings; use the
assigned-population check.

Use assignment evidence from the assigned population at its declared
randomization grain. Triggered counts describe an outcome subset, not
assignment-law evidence.

- **`exploratory_unadjusted` means no family adjustment.** Treat that result
  as exploratory rather than as a confirmatory discovery. If the question is
  decision-critical, define the appropriate family and role before using
  results to decide; see [Multiplicity](../guides/multiplicity.md). Filtering displayed
  rows does not change the comparison family scope.
- **A sampling result does not imply a posterior.** Sampling estimates,
  confidence sets, p-values, and significance remain distinct from posterior
  estimates and probabilities. If `posterior_available` is false, use its
  recorded reason; do not reconstruct a posterior from sampling fields. Read
  the valid sampling interval if that is the question, or choose a supported
  posterior route if a Bayesian decision is required.

`posterior_estimate` is the posterior median, not necessarily its mean.
[`RelativeLiftPrior`](bayesian-results.md#relativeliftprior-specify-fractional-relative-lift)
uses fractional relative change; unwrapped priors retain their route-specific
units, including log lift on randomized relative-lift routes.

When a prior is supplied and the posterior is available, the readout also
prints its posterior estimate and one probability: for a metric that declares
`preferred_direction`, `chance_to_beat_favorable()`, the posterior probability
that the lift lies on its favorable side of zero; otherwise the direction-free
`chance_to_beat()`. The test `alternative` never chooses the side. The frame field
`posterior_prob_favorable_reason_code` distinguishes an absolute-margin null,
missing direction, and a neutral direction; it is null when a favorable
probability is available or the posterior itself is unavailable.

The frame's `posterior_prob_favorable` uses the declared null; the displayed
`posterior_chance_to_beat` uses zero. See the
[probability definitions](bayesian-results.md#prob_favorable-p_value-and-stat_sig).
Saved results replay the retained update once. A numerical failure in one
posterior query preserves other successful queries and their recorded values
or reasons; see [availability and replay](bayesian-results.md#availability-replay-and-approximation).

- **A triggered result answers a different population question.** It includes
  units at their first eligible trigger and anchors their outcome window there.
  Keep it separate from the assigned-population result and its multiplicity
  family. Conditioning on triggering is causally valid only under the
  experiment's assumptions; triggering affected by treatment changes the
  estimand and can introduce selection bias. Use the assigned result for an
  assignment-based estimate when that is the intended question.


## Program verdict

`result.decisions.program` combines the primary and guardrail results into one
ship decision: its `status` is `pass`, `block` or `not_evaluated`, and its
`reason_codes` say why. Each primary is tested as the plan declares it,
two-sided by default, and a rejection supports it only on the side its
`preferred_direction` names. Each verdict in `result.decisions.cells` records
that side in `direction`: `favorable`, `adverse`, `not_established` (the
confidence set lies on both sides of the null) or `unspecified` (the metric
declares no direction). `direction` is `None` when the cell does not reject.

| `status` | Reason code | Meaning |
|---|---|---|
| `pass` | none | Every primary rejects on its favorable side, every guardrail is certified (its test rejects: the treatment is not worse than control by its margin or more), and every assignment integrity check reads `not_rejected`. |
| `block` | `decision.primary.adverse` | A primary rejects on its adverse side: the treatment is significantly worse. |
| `block` | `decision.primary.not_rejected` | A primary does not reject its null. |
| `block` | `decision.primary.direction_not_established` | A primary's confidence set lies on both sides of the null, so the side of its effect is not established. |
| `block` | `decision.guardrail.not_certified` | A guardrail's test does not reject, so the data do not show the treatment is within its margin. A guardrail's test is one-sided, so this is not a finding of harm either. |
| `block` | `integrity.<status>` | An assignment integrity check reads a status other than `not_rejected`, for example `integrity.failed`; `integrity.unknown` means none was recorded. These codes also accompany every other `block` and `not_evaluated` verdict. |
| `not_evaluated` | `decision.primary.not_evaluated` | The plan declares no primary, or a primary result is unavailable. |
| `not_evaluated` | `decision.primary.direction_unspecified` | A primary rejects under a two-sided plan but declares no `preferred_direction`, so neither side is favorable. Declare the direction, or a one-sided `alternative` that names the favorable side. |
| `not_evaluated` | `decision.guardrail.not_evaluated` | A guardrail result is unavailable. |

When several causes apply, the first of these sets the status: an unavailable
primary, a primary code that blocks, a rejecting primary with no declared
direction, an unavailable guardrail, a guardrail that is not certified, then
integrity. Every guardrail declares a margin, `margin` or `margin_abs` on the
metric or on its `ExperimentMetric` plan entry; a guardrail with neither
refuses before any data is read, with `plan.guardrail.margin_required`. A
one-sided `alternative` must name the favorable side of every
primary that declares a direction: a plan that tests a primary's adverse side
refuses before any data is read, with `plan.primary.alternative_direction`. A
run saved by an earlier release has no favorable side in its decision plan, so
deciding it again reads `decision.primary.direction_unspecified` for a
rejecting primary; run the experiment again to record the sides.

## Fixed horizon: guard the missing point

A readout table keeps the metric estimates first and puts source checks and
qualifications in expandable sections. This example has zero control conversions:
the relative point is unavailable, but its confidence set still informs the result.
Render it with the `tables` extra installed.

```python
from random import Random

import polars as pl

import increment
from increment.tables import readout_table

rng = Random(13)
n = 200
arms = ["treatment" if rng.random() < 0.5 else "control" for _ in range(n)]
df = pl.DataFrame(
    {
        "user_id": [f"u{i:03d}" for i in range(n)],
        "variant": arms,
        "revenue": [10.0 + (i * 7) % 11 + (arm == "treatment") for i, arm in enumerate(arms)],
        "converted": [int(arm == "treatment" and i % 5 < 2) for i, arm in enumerate(arms)],
    }
)
experiment, reader = increment.from_frame(
    df,
    shape="summary",
    unit="user_id",
    group="variant",
    design=increment.Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
    ),
    metrics={"revenue": "mean", "converted": "conversion"},
)
results = increment.run(experiment, reader).readout()

readout_table(results, title="Revenue and conversion")

# The default frame retains qualified evidence; selected views retain requested
# projection columns and view_partial.
decision_table = results.to_frame(backend="polars", columns="summary")
custom_table = results.to_frame(
    backend="polars",
    columns=["metric", "group_id", "method", "lift", "lb", "ub"],
)
```

`to_frame(columns="summary")` is a compact per-model preset; the default
`columns=None` returns the full projection, unknown custom column names
raise `results.frame.unknown_columns`, and a single column name passed as a
string, such as `columns="lift"`, raises `results.frame.columns_string`; pass
`columns=["lift"]`.

??? info "What the summary preset keeps"
    `columns=None` remains the full projection. Each `"summary"` preset contains
    decision statistics (`stat_sig`, `p_value`, and `p_value_reason_code`) and
    available arm unit counts and raw means (`n_control`, `n_treat`,
    `mean_control`, and `mean_treat`; on an unclustered ratio row each mean is
    the arm's ratio, its numerator total over its denominator total, and a
    quantile row carries counts only), plus row identity (`estimand` and
    `value_scale`), `population`, a population qualification, including skipped
    outcomes and identification restrictions, null when the row covers its whole
    analysis population,
    `decision_scope_complete`, and `multiplicity_status`; breakout
    and daily summaries also retain segment identity and daily unavailability
    reasons. Models without a summary preset refuse. Every view appends
    `view_partial`, including custom column sequences, so a sliced collection
    remains visibly partial. A custom sequence is checked against the projection's
    column names and returned in canonical projection order before `view_partial`;
    unknown names raise `results.frame.unknown_columns`.




## When relative inference is unavailable

- An exact conversion row whose control arm has zero events. The ratio has a
  zero denominator, but the exact binomial set `r.binomial_set` still bounds the
  lift.
- A joint ratio set with no representable point. The set is
  `r.relative_confidence_set`, and `r.relative_confidence_set.point_unavailable_reason`
  names the reason.
- A fixed-horizon mean row whose arm summaries block the log scale:
  `r.relative_unavailable_reason` is `"nonpositive_arm_mean"` (an arm mean is
  zero or negative), `"delta_method_unreliable"` (an arm mean is close to zero
  relative to its standard error) or `"zero_variance"` (one arm's outcomes are
  constant). There is **no** relative lift and **no** relative set. An otherwise
  estimable row keeps its additive difference in `r.abs_diff`; check `r.abs_lb`
  and `r.abs_ub` before use. When both arms are constant, the cell instead has
  `estimation.engine.lift_guard` with reason `"zero_variance"`, regardless of
  whether the means are positive, zero or negative. When an additive interval
  is present and the row's null is the unshifted zero (no absolute or relative
  margin declared), it is the
  row's decision: `r.p_value()` is the additive test of the difference against
  zero under the row's alternative, using the reference the interval was cut
  from (Welch `t` or Normal, `r.abs_reference_kind`), and `r.stat_sig()` is
  whether that interval excludes zero. Such a row takes part in its family on
  that evidence and, when selected, has its additive interval reissued at the
  family level. A row with no additive interval, or one that declares a
  relative margin (which has no additive counterpart), keeps
  `r.p_value() == 1.0` and `r.stat_sig()` False: a non-rejection, never a
  discovery. A declared prior leaves this row unchanged and marks only its
  posterior unavailable (`r.posterior_reason_code == "estimation.engine.lift_guard"`).
  A ratio metric's additive difference depends on its denominator means as
  well, so when either arm's denominator mean is too noisy (the condition of
  the `ratio_denominator_precision` note), a cell that would take any of these
  three reasons fails with `estimation.engine.lift_guard` instead. For a scalar
  CUPED row, the denominator mean checked is the CUPED-adjusted one the row
  divides by, whose uncertainty includes that of the covariate mean pooled over
  both arms; the row's `ratio_denominator_precision` note reads the same mean.
- A mixed-CUPED (`cuped_linear`) row whose relative projection cannot be
  represented: `r.relative_unavailable_reason == "relative_unrepresentable"`,
  with the exact refusal in `r.relative_error_code`. The relative point lies
  outside what a float can hold (the log-scale lift underflows to a total loss
  or overflows) or the projection is not finite; the additive difference and its
  `t` interval survive in `r.abs_diff`, `r.abs_lb` and `r.abs_ub`, and an
  absolute-margin guardrail still decides from them. When only the relative
  *interval* is unrepresentable (at the nominal level or after FCR widening),
  the row keeps its point and sampling statistics, `r.lift.lb`/`r.lift.ub` are
  `None`, `r.relative_unavailable_reason` stays `None` and
  `r.relative_error_code` names the refusal; `r.p_value()` still answers.
- A row whose joint relative covariance is unusable: it cannot be represented as
  a float (extremely large scores) or is not positive semidefinite (a singular
  positive semidefinite covariance is still usable).
  `r.relative_unavailable_reason` is `"joint_covariance_unrepresentable"` or
  `"joint_covariance_indefinite"`, and there is **no** relative set. Whether the
  point survives depends on the producer: an adjusted estimate with extremely large
  scores has `r.lift is None`, while other rows keep the point and withhold
  only its bounds (see "A point without an interval"). Only `r.abs_diff` is
  guaranteed to survive: `r.abs_se`, `r.abs_lb`, and `r.abs_ub` can each be
  `None`, so check them before use.
- A winsorized metric with a `confidence_set`. A missing point leaves
  `r.confidence_set.relative` with a status and reason per endpoint (for
  example `unbounded` with `denominator_nonseparation`), and the additive
  interval stays in `r.abs_lb` and `r.abs_ub`.
- A sequential row whose point is withheld. The confidence set is in
  `r.sequential_result.bounds`, and `r.sequential_result.point_reason` names the
  reason. An asymptotic set can itself be unavailable: check that
  `r.sequential_result.bounds.status` is not `"unavailable"` before reading
  endpoints, and read `bounds.reason` when it is.


## Significance, p-values and selection

`r.p_value()` is the row's **unadjusted** sampling p-value; it is never
divided by a multiplicity factor. For fixed-horizon rows, `r.stat_sig()` compares
that p-value with `decision_alpha`, the level the row's own construction decides
at, which a Bonferroni-split primary or a family reissue sets below the plan's nominal
alpha. Registered sequential rows have no p-value (`p_value()` refuses); their
`stat_sig()` verdict reads the sequential result directly. `r.discovery` is different:
it is the raw family selection result, not another significance verdict, and can
differ from `r.stat_sig()`.

`r.reintervalize(alpha)` rebuilds a row's interval from retained evidence.
For a registered plan or selected family row, `alpha` cannot exceed its
declared or selected allocation; a larger request refuses with
`results.operation.alpha_above_allocation`. Re-run with a new registered plan
to change the planned alpha instead of widening a result after analysis.

??? info "Statistical details: decision level and disclosures"
    For fixed-horizon rows, the decision compares the p-value with the level
    shown as `decision_alpha` in the row's representation: `r.lift.alpha` for a
    two-sided or open-sided interval, half of it for a closed one-sided interval
    (the display alpha is central-equivalent), `r.binomial_set.decision_alpha` for an
    exact conversion row, and the additive interval's central-equivalent `r.abs_alpha`
    for an additive decision: use `r.abs_alpha` for a two-sided alternative and
    `r.abs_alpha / 2` for a one-sided alternative.
    A Bonferroni-split primary or a family reissue sets it below the plan's nominal
    alpha, so `p_value() <= decision_alpha` holds exactly when `stat_sig()` (an exact
    binomial row decides with a strict `<`).
    Sequential rows instead decide from their retained confidence sequence.

    A conversion family member carrying `delta_evidence.composite` reports
    its count-based composite p-value. Its exact reading retains its nominal
    level and tested null. Retesting a copied row with a changed `null_lift`
    reads the same counts against that new null at the retained nominal level;
    it does not reuse the original null's exact p-value.

    `r.family_procedure` preserves the canonical correction name (`"e_bh"`,
    `"bh"`, or `"bonferroni"`) alongside the family scope and selection. Rows
    restored from payloads predating this field keep it as `None`; their display
    reports that the procedure was not recorded rather than inferring it from
    the interval or guarantee.

    The ordinary representation and `readout_table` place a selection
    qualification next to the result, including its procedure,
    exploratory/confirmatory role, comparison family, and applicable guarantee
    or assumption; these disclosures do not change the stored selection or
    interval. `readout_table` keeps estimate evidence compact and shows
    decision-scope completeness, partial-view state, and multiplicity
    provenance as header notes when informative;
    the fields remain on result objects and in `to_frame()`, and failure
    rows keep a concise `Failure` column with their full structured context
    on the result object.

### Small segments are flagged, not withheld

A `BreakoutEstimate` or `DailyLiftEstimate` whose control or treatment arm has
fewer than 50 units carries `r.low_reliability=True`. The flag is a caveat:
with so few units an approximate interval's coverage can drift from its stated
level, most for skewed outcomes. It does not change the row: its interval,
`p_value()`, `stat_sig()` and family membership are computed as for any other
row, so a flagged segment can be selected and significant. The interpretation
line of a fixed-horizon flagged row ends with the caveat; read the interval
with that sample size in mind. A cell with fewer than 2 units in an arm, under a
method that estimates its variance, is different: it has no estimate and comes
back as an unavailable `few_units` row outside the family (see
[Multiplicity](../guides/multiplicity.md)).

## When a point is missing

`r.lift` is `None` when no finite point estimate exists. Do not assume a
missing point comes with a set: when `r.relative_unavailable_reason` is set,
the row has **no** relative set, so read the additive `r.abs_diff`, plus
`r.abs_lb` and `r.abs_ub` when they are not `None`. When the reason is
`None`, read the set named in [What to read](#what-to-read).

A missing point does not erase the evidence. The `converted` row is
significant; its interval lives on `r.binomial_set`, and the upper end is
unbounded. `require_lift()` returns the point or raises a coded refusal, for
when a missing point should stop the program rather than be handled:

```python
from increment.estimators import CodedError

row = next(r for r in results if r.metric == "converted")
assert row.lift is None and row.reference_kind == "binomial"
assert row.stat_sig()
bset = row.binomial_set
assert bset.lower > 0 and bset.upper is None  # lift scale; None means unbounded

try:
    row.require_lift()
except CodedError as err:
    assert err.code == "estimation.results.lift.binomial_lift_availability"
else:
    raise AssertionError("a set-only row has no point to require")
```

Two of the other causes are reproducible with small frames. A mean metric
whose control mean is negative has no relative lift and no relative set; its
additive interval carries the decision:

```python
import polars as pl

import increment

k = 40
negative = pl.DataFrame(
    {
        "user_id": [f"u{i:03d}" for i in range(2 * k)],
        "variant": ["control"] * k + ["treatment"] * k,
        "delta": [-3.0 + (i * 7) % 5 for i in range(k)] + [-1.0 + (i * 7) % 5 for i in range(k)],
    }
)
experiment, reader = increment.from_frame(
    negative,
    shape="summary",
    unit="user_id",
    group="variant",
    control="control",
    metrics={"delta": "mean"},
)
flat_mean = increment.run(experiment, reader).readout()[0]

assert flat_mean.lift is None and flat_mean.relative_confidence_set is None
assert flat_mean.relative_unavailable_reason == "nonpositive_arm_mean"
assert flat_mean.abs_lb < flat_mean.abs_diff < flat_mean.abs_ub
assert flat_mean.stat_sig() is (flat_mean.abs_lb > 0.0)  # the additive interval decides
assert flat_mean.p_value() <= 1.0
```

A winsorized metric whose control arm sums to zero keeps a confidence set with
a finite lower and an unbounded upper relative endpoint, each with its own
status:

```python
import polars as pl

import increment

k = 40
zero_control = pl.DataFrame(
    {
        "user_id": [f"u{i:03d}" for i in range(2 * k)],
        "variant": ["control"] * k + ["treatment"] * k,
        "revenue": [0.0] * k + [float(1 + (i * 7) % 5) for i in range(k)],
    }
)
experiment, reader = increment.from_frame(
    zero_control,
    shape="summary",
    unit="user_id",
    group="variant",
    control="control",
    metrics=[
        increment.MetricSpec(
            name="revenue",
            type="mean",
            winsorization={
                "upper_percentile": 0.9,
                "support": {"lower": 0.0, "provenance": "Revenue is nonnegative by definition"},
                "inference": {"method": "joint-rank-projection-v1"},
            },
        )
    ],
)
winsorized = increment.run(experiment, reader).readout()[0]

relative = winsorized.confidence_set.relative
assert winsorized.lift is None and winsorized.reference_kind == "confidence_set"
assert relative.lower.status == "finite" and relative.upper.status == "unbounded"
assert winsorized.abs_lb < winsorized.abs_diff < winsorized.abs_ub
```

### A point without an interval

A point can exist while its relative interval does not. When the estimated
variance of the relative contrast is exactly zero, the row keeps the point,
withholds the relative bounds and relative-scale decision, and names the
reason; a row with `null_abs` can still decide from available additive
bounds. Clustered data whose values are identical within each arm is one
example:

```python
m = 100
degenerate = pl.DataFrame(
    {
        "user_id": [f"u{i:03d}" for i in range(2 * m)],
        "variant": ["control"] * m + ["treatment"] * m,
        "store": [f"s{i // 2:03d}" for i in range(2 * m)],
        "revenue": [10.0] * m + [11.0] * m,
    }
)
experiment, reader = increment.from_frame(
    degenerate,
    shape="summary",
    unit="user_id",
    group="variant",
    control="control",
    metrics={"revenue": "mean"},
    cluster="store",
)
flat = increment.run(experiment, reader).readout()[0]

assert flat.lift is not None and flat.lift.lb is None and flat.lift.ub is None
assert flat.relative_unavailable_reason == "zero_relative_variance"
assert not flat.stat_sig()  # no interval, so no decision
assert flat.abs_diff == 1.0  # the additive difference is still reported
```

Check `lb` and `ub` against `None`, or read `r.relative_unavailable_reason`
first, before formatting them. A finite point with
`"joint_covariance_unrepresentable"` or `"joint_covariance_indefinite"` is
the same case: its bounds are `None`; inspect the row's representation and reason.


## One-sided tests

A directional conversion test returns an open interval. `open_side` names the
unbounded end, and that bound is `None`:

```python
import increment

n = 100
purchases = pl.DataFrame(
    {
        "user_id": [f"u{i:03d}" for i in range(2 * n)],
        "variant": ["control"] * n + ["treatment"] * n,
        "purchased": [1] * 30 + [0] * 70 + [1] * 45 + [0] * 55,
    }
)
experiment, reader = increment.from_frame(
    purchases,
    shape="summary",
    unit="user_id",
    group="variant",
    control="control",
    metrics=[increment.MetricSpec(name="purchased", type="conversion")],
    plan=increment.AnalysisPlan(primary="purchased", alternative="greater"),
)
directional = increment.run(experiment, reader).readout()[0]

lift = directional.lift
assert lift.open_side == "upper" and lift.ub is None
assert lift.lb <= lift.value  # the finite bound and the point share one scale
assert lift.excludes(0.0) and directional.stat_sig()
```

`excludes()` reads only the finite side of an open interval. Read `open_side`
instead of assuming it is set: an ordinary fixed-horizon mean row tests the
same direction but returns a closed interval.

??? info "Statistical details: one-sided levels"
    A one-sided test spends all of `alpha` on its single tail, so its `level`
    is the central equivalent: `level=0.9` for the default `alpha=0.05`. A
    secondary row selected into the discovery family is the exception: its
    interval is selection-adjusted, so it keeps its open side at a different
    `level` (for example `open_side == "upper"` at `level=0.975`).

## Sequential inference: two coordinate systems

A sequential row stores its confidence set in exact **ratio** coordinates,
where `1.0` means no effect, and displays it on the **lift** scale, where
`0.0` means no effect. Know which one you are reading:

| Where | Scale |
|---|---|
| `r.sequential_result.bounds` and the `ratio_set` in the row's `repr` | Ratio, exact `Fraction` endpoints. |
| `r.lift.value` | Lift point estimate (float); `0.0` means no effect. |
| `r.lift.lb`, `r.lift.ub`; frame columns `lb`, `ub` | Displayed lift bounds: ratio endpoints minus one, rounded outward to floats; withheld when no single interval is displayed. |
| Frame columns `sequential_lower`, `sequential_upper`; sequential readout `lower`, `higher` | Retained-set endpoints on the lift scale, rounded outward to floats. For a disconnected set these are outer endpoints, **not a confidence interval**; inspect `sequential_status` and `sequential_components`. |

!!! warning "A disconnected set is not an interval"
    Asymptotic sets can be disconnected, empty, or unbounded. For a
    disconnected or empty set `r.lift` carries only the point, because
    collapsing a set to its hull would misstate it; read `sequential_status`
    and `sequential_components` for the geometry. A missing endpoint is
    `None` and is never replaced by a number on the wrong scale. Lift-scale
    endpoints are never narrower than the ratio bounds, because rounding
    moves them outward.

```python
import polars as pl

import increment

k = 200
monitored = pl.DataFrame(
    {
        "unit": [f"u{i:04d}" for i in range(2 * k)],
        "arm": ["control"] * k + ["treatment"] * k,
        "enrolled_on": [1] * (2 * k),
        "revenue": [10.0 + (i * 37) % 17 for i in range(k)]
        + [11.5 + (i * 37) % 17 for i in range(k)],
    }
)
experiment, reader = increment.from_frame(
    monitored,
    shape="summary",
    unit="unit",
    group="arm",
    design=increment.Randomized(
        control_group="control", allocation={"control": 0.5, "treatment": 0.5}
    ),
    metrics=[increment.MetricSpec(name="revenue", type="mean")],
    experiment_id="revenue-monitor",
    plan=increment.AnalysisPlan(
        primary="revenue",
        inference=increment.InferenceSpec(
            kind="asymptotic_mean", expected_decision_sample_size=400
        ),
    ),
    exposure_date="enrolled_on",
)
sequential = increment.run(experiment, reader).readout()
row = sequential[0]
assert row.inference != "fixed"

lift = row.lift  # lift scale
bounds = row.sequential_result.bounds  # ratio scale
assert lift.lb <= lift.value <= lift.ub
assert float(bounds.lower) <= 1 + lift.value <= float(bounds.upper)
assert lift.lb <= float(bounds.lower) - 1 and float(bounds.upper) - 1 <= lift.ub

frame = sequential.to_frame(backend="polars").row(0, named=True)
assert frame["sequential_status"] == "bounded"
# The frame's sequential endpoints are lift-scale: they surround the lift
# point, which a ratio-scale interval around 1.0 would not.
assert frame["sequential_lower"] <= frame["lift"] <= frame["sequential_upper"]
```

The exact `always_valid` route for conversion metrics reads the same way. Its
bounds are `Fraction` ratios and its certificate adds `log_e`, the evidence
against the registered null:

```python
from fractions import Fraction

registered = pl.DataFrame(
    [
        {"unit": f"{i:08d}-{arm}", "arm": arm, "outcome": value, "exposure": i}
        for i, pair in enumerate(zip([0, 0, 0, 1] * 50, [0, 1, 1, 1] * 50, strict=True))
        for arm, value in zip(("control", "treatment"), pair, strict=True)
    ]
)
experiment, reader = increment.from_frame(
    registered,
    shape="summary",
    unit="unit",
    group="arm",
    exposure_date="exposure",
    metrics=[increment.MetricSpec(name="outcome", type="conversion")],
    design=increment.Randomized(
        control_group="control", allocation={"control": 0.5, "treatment": 0.5}
    ),
    experiment_id="experiment",
    plan=increment.AnalysisPlan(
        primary="outcome",
        inference=increment.InferenceSpec(kind="always_valid", baseline_rate=Fraction(3, 10)),
    ),
)
exact = increment.run(experiment, reader).readout()[0]

result = exact.require_sequential_result()
assert exact.inference == "always_valid" and exact.stat_sig()
assert result.bounds.lower <= 1 + Fraction(exact.lift.value) <= result.bounds.upper
assert exact.lift.lb <= float(result.bounds.lower) - 1
assert result.log_e > 0
```

See [Registered sequential inference](../guides/sequential-inference.md) for how these
sets are built, including the e-BH secondary family.

## Switchback contrasts are additive

`from_switchback_frame` returns a `ContrastResults` readout. Each `ContrastResult`
carries an additive `estimate` in the metric's own units, with `null_abs` as
its null. This panel has four independent blocks over a three-unit roster:

```python
import math

import increment
from increment.estimators import SharedScheduleOrder, SwitchbackAssignment, SwitchbackWindow

orders = [("control", "treatment")] * 2 + [("treatment", "control")] * 2
shifts = [-1, 1, -2, 2]
panel = pl.DataFrame(
    [
        {
            "unit": f"u{unit}",
            "cycle": block,
            "period": period,
            "step": 0,
            "group": group,
            "value": 10.0 + (effect + shifts[block]) * (group == "treatment"),
        }
        for unit, effect in enumerate([4, 6, 8])
        for block, order in enumerate(orders)
        for period, group in enumerate(order)
    ]
)
experiment, reader = increment.from_switchback_frame(
    panel,
    unit="unit",
    cycle="cycle",
    period="period",
    step="step",
    group="group",
    metrics={"value": "mean"},
    identification=increment.Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
    ),
    assignment=SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=0.5),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    ),
)
contrasts = increment.run(experiment, reader).readout()
c = contrasts[0]

estimate = c.estimate
assert estimate.lb <= estimate.value <= estimate.ub and estimate.open_side is None
assert c.alternative == "two-sided" and c.null_abs == 0.0
assert math.isclose(estimate.value, 6.0)  # the mean unit effect, in outcome units
```

The estimate is not a relative lift. `ContrastResult` has no `stat_sig()`;
the readout adapter below supplies the verdict. See
[Switchback contrasts](../guides/switchback.md) for the estimand and its unit-cycle
`standard_error_unavailable_reason`, [Multiplicity](../guides/multiplicity.md) for
`role`, `discovery`, and `family_q`, and
[Observational comparisons](../guides/observational.md#near-zero-baselines-reporting-the-additive-effect)
for `relative_unavailable_reason`.

## Results as frames and flat rows

Every result list converts to a frame in your preferred library with
`to_frame(backend="polars")` (keyword-only for `ContrastResults`). A
`relative_confidence_set` or winsor `confidence_set` appears only as a `repr`
text column of the same name, so read those sets from the result object and
use `abs_lb` and `abs_ub` for the additive interval.

| Row | Frame columns |
|---|---|
| Lift row | `stat_sig`, `p_value`, `p_value_reason_code`; available arm unit counts and raw means appear as `n_control`, `n_treat`, `mean_control`, and `mean_treat`. On an unclustered ratio row each mean is the arm's ratio, its numerator total over its denominator total; a quantile row carries counts only. |
| Set-only exact binomial row | `set_lower`, `set_upper`, `set_level`, `set_numerical_qualification`, from `binomial_set` only. |
| Sequential row | `sequential_lower`, `sequential_upper`, `sequential_status`, `sequential_components`. |

??? info "Statistical details: `set_numerical_qualification`"
    `scipy_special_function_error_model_conditional_v1` marks an enclosure
    conditional on the deployed SciPy/Boost special-function error model;
    `legacy_unrecorded_v1` marks an older serialized set that records no
    arithmetic qualification claim.

```python
table = results.to_frame(backend="polars")
converted = table.filter(pl.col("metric") == "converted").row(0, named=True)
assert converted["lift"] is None
assert converted["set_lower"] is not None and converted["set_upper"] is None

contrasts = increment.run(experiment, reader).readout()
assert "estimate" in contrasts.to_frame(backend="polars").columns
```

`increment.tables.estimates_to_readout` adapts either family to one flat
`dict` per row, so one loop or one dataframe reads a mixed list of
`LiftEstimate`, `BreakoutEstimate`, `DailyLiftEstimate`, and `ContrastResult`
rows:

| Key | Meaning |
|---|---|
| `lift`, `lower`, `higher`, `level`, `open_side` | The row's estimate and interval. On a contrast row `lift` holds the additive estimate, so read it with `value_scale`. `open_side` comes from the row's `lift`, so a set-only row's open upper end shows only as `higher is None`. |
| `coverage_alpha` | The displayed interval's stored noncoverage budget, such as `0.05` for 95% coverage. It survives when `level` rounds to `1.0`; null means the budget is unavailable. It is not a family allocation or a reconstructed complement. |
| `stat_sig`, `null_lift`, `null_abs` | The verdict and the nulls it was tested against. |
| `value_scale`, `estimand`, `inference`, `role`, `discovery` | Row identity and status. Contrast rows set `value_scale="absolute"` and `group_id=treatment_group`. |
| `decision_scale`, `decision_available` | `LiftEstimate`, `BreakoutEstimate`, and `DailyLiftEstimate` only: the scale the verdict is made on (`"absolute"` for a declared absolute margin, an additive-zero decision, or a native absolute row; `"relative"` otherwise), and whether a `False` verdict is a genuine non-rejection rather than the absence of a test. |
| `sequential_*` | Added when the row is sequential. |

```python
from increment.tables import estimates_to_readout

contrasts = increment.run(experiment, reader).readout()
rows = estimates_to_readout([*results, *contrasts])
by_metric = {row["metric"]: row for row in rows}

unbounded = by_metric["converted"]
assert unbounded["lift"] is None and unbounded["lower"] > 0
assert unbounded["higher"] is None and unbounded["stat_sig"]

additive = by_metric["value"]
assert additive["value_scale"] == "absolute"
assert additive["group_id"] == additive["treatment_group"] == "treatment"
assert additive["lower"] <= additive["lift"] <= additive["higher"]
```

??? info "Install notes"
    The adapter needs only the core install: `estimates_to_readout` imports
    without `pandas` or `coeftable`, and in a wheel-only environment with
    `pyarrow` and neither of them it converted a zero-control conversion row
    to `lift=None`, a finite `lower`, `higher=None`, and `stat_sig=True`.
    Rendering the rows with `readout_table` requires the `tables` extra.
    `to_frame()` uses the input dataframe's library by default. Results without
    a dataframe input prefer `pandas`, then `polars`, then `pyarrow`; pass
    `backend="pandas"`, `"polars"`, or `"pyarrow"` to choose explicitly.

## Combined experiment results

`SynthesisResult.to_frame(backend=...)` returns a combined result as one
frame: one row per experiment, in the order of `records` (sorted by
experiment ID), then a `combined` row and, when the set's `model` is
`"exchangeable"`, a `new_setting` row for the effect in a new setting. Every
column can be null. On pandas the columns use the extension dtypes `string`,
`Float64` and `Int64`, so a null shows as `<NA>`, never `NaN`; on polars and
pyarrow they are `String`, `Float64` and `Int64`.

| Column | Type | Experiment row | `combined` row | `new_setting` row |
|---|---|---|---|---|
| `row_kind` | string | `"experiment"` | `"combined"` | `"new_setting"` |
| `experiment_id`, `setting` | string | the experiment's | null | null |
| `scale` | string | the set's `scale` | same | same |
| `status` | string | `available`; `unavailable`, the run gave no estimate on this scale; or `missing`, no run was added | `available` when `estimate` is present, else `unavailable` | same as `combined` |
| `estimate` | float | the experiment's estimate | the combined estimate | the center of the new-setting interval |
| `lower`, `upper` | float | the experiment's own 95% interval | the combined interval | the range for the effect in a new setting |
| `display_estimate`, `display_lower`, `display_upper` | float | `estimate`, `lower` and `upper` as shown: unchanged on `difference`, a fractional lift on `percent` | same | same |
| `reason_code`, `reason_context` | string | why `estimate` is null | same | same |
| `interval_reason_code`, `interval_reason_context` | string | why `lower` and `upper` are null although `estimate` is present | same | same |
| `display_reason_code`, `display_reason_context` | string | why `display_estimate` is null although `estimate` is present | same | same |
| `display_interval_reason_code`, `display_interval_reason_context` | string | why the display bounds are null although `lower` and `upper` are present | same | same |
| `weight` | float | the experiment's share of the combined estimate | null | null |
| `without_this_experiment_estimate` | float | the combined estimate with this experiment left out | null | null |
| `without_this_experiment_reason_code`, `without_this_experiment_reason_context` | string | why `without_this_experiment_estimate` is null | null | null |
| `n_control`, `n_treat` | integer | the run's arm counts | null | null |
| `se` | float | the experiment's standard error on the set's scale | null | null |
| `reference`, `reference_df` | string, float | the distribution the experiment's interval uses (`normal` or `t`) and, for `t`, its degrees of freedom | null | null |
| `summary_row` | string | from `ExperimentArchive.combine` with a summary table: `used`, the estimate was computed from the experiment's row; `used_without_assigned_counts`, the same, with every assigned unit assumed analyzed; `ignored_for_run`, the row was ignored because the experiment has a run; else null | null | null |
| `cautions` | string | null | every code in `result.cautions`, joined with semicolons, or null when there are none | same as `combined` |

- **One reason per null.** Each reason pair is filled only when its own value
  is null and the value it derives from is present, so one row can explain a
  missing interval, a missing display value and a missing leave-one-out
  estimate at once. A context is JSON text: a run removed from the archive
  keeps its `removed_at` and `note`.
- **Experiment intervals.** An experiment row's `lower` and `upper` are that
  experiment's own unadjusted 95% interval on the set's scale, computed from
  its saved estimate and standard error. They match the interval in its
  readout only when that readout used alpha 0.05 with no multiple-comparison
  adjustment. Read them as each experiment's result, not as a test across the
  set.
- **Weights.** `weight` is null only when the combined estimate is withheld,
  and then on every experiment row, with the reason for both nulls in
  `without_this_experiment_reason_code`. With two experiments, leaving one out
  leaves too few to combine, so `without_this_experiment_estimate` is null
  with `synthesis.too_few`.
- **Sampling inputs.** `se`, `reference` and `reference_df` are each
  experiment's own, for re-running or checking the combination in another
  tool. They are null when `estimate` is, `reference_df` is also null for a
  `normal` reference, and all three are null on the `combined` and
  `new_setting` rows, whose uncertainty is in `lower` and `upper`.
- **Summary table rows.** `summary_row` shows `result.summary_rows`, which
  lasts only for the session: `to_json` leaves it out, so a result read back
  with `SynthesisResult.from_json` has `summary_row` null on every row.
- **Cautions.** `cautions` carries the codes needed to keep a frame export from
  losing the result's assumption, assignment and measured-range cautions. Use
  `result.cautions` for their structured context.

The spread between experiments is reported once for the result, not per row,
in `result.heterogeneity`. `i2`, `i2_lb` and `i2_ub` are Higgins and
Thompson's I² from Cochran's Q and its 95% range, the same quantities a
breakout reports (see [are segment effects different?](../guides/heterogeneity-and-rollout.md#segment_heterogeneity-are-segment-effects-different)):
the point is null below five experiments and the range is null with two.
When the combined estimate is present, `heterogeneity.reason` explains only a
null `tau` and `tau2`, and a null `q` means Q was outside the representable
numeric range.

`result.qualifications` names each experiment that keeps the combined
intervals null, with its `reason`, such as `assignment_check_failed` for an
assignment check that found an imbalance; the combined estimate, weights and
leave-one-out estimates stay. `result.cautions` names what an interval rests on
without being checked, such as `synthesis.assignment_not_checked` with the
`experiment_ids` whose assignment was not checked,
`synthesis.assumptions_defaulted` with the setting `assumptions` the set left
unstated, `synthesis.percent_skew` with the `leftover_bias` of a percent mean, or
`synthesis.study_count_beyond_measured` with `k` experiments past the
`k_measured` the intervals were checked with; it is derived from the result, so
a result read back with `from_json` has the same cautions.
`result.qualification_version` names the qualification the intervals follow:
`replication_v4` for a set without a CUPED estimate, `replication_v5` for one
with. A saved result recording an earlier version, or naming the percent scale
`log_ratio`, refuses `synthesis.invalid_wire` on `from_json`.

On the `percent` scale, an experiment row's `estimate` is the run's own log
ratio. The `combined` and `new_setting` rows, the weights and the leave-one-out
estimates use each unadjusted lift less its small-sample bias, half the
difference between its groups' `relative_variances` on the record. When the
bias left after that correction is more than .15 of the mean interval's
standard error, `mean.interval_reason` is `synthesis.interval_not_qualified`
with `reason` `percent_skew_too_large` and that `leftover_bias`.

## Track record

`ExperimentArchive.track_record` returns a `TrackRecord`; the
[track record guide](../guides/track-record.md) says what each line answers.

| Field | Meaning |
|---|---|
| `average` | `estimate`, `lower`, `upper`: the average effect of the included experiments and its 95% range. `measured`: the plain average of what was measured, equal to `estimate` unless experiments checked as they ran were corrected. `n_included` of `n_selected` experiments were used. |
| `next_experiment` | `probability_increase`: the chance that the next similar experiment's true effect is an increase. `lower`, `upper`: a central 95% range for that effect. |
| `decisions` | The decision and launch counts of the experiments with a decision rule, as in a [decision summary](../guides/portfolio-decisions.md). |
| `experiments` | One line per selected experiment: `status` `included` with `estimate` and `se`, or `left_out` with `reason`; `cautions`, the codes naming it; `launch` and `launch_date`. |
| `cautions` | What the numbers rest on without being checked, each with the experiments or counts it names. |
| `as_of` | The time the record describes: the `as_of` given, or the time of the call. |
| `scale` | `difference`, effects in the metric's units, or `percent`, effects as log ratios of the group means, as in a combined result. |

When `average` or `next_experiment` is unavailable, every number on it is `None`
and `reason` holds the code and context: `track_record.too_few` with the
`experiments` that could be used, or `track_record.infinite_variance` or
`track_record.not_positive_ratio_scale` with the `metric`. When only the
average's range is withheld, `lower` and `upper` are `None` and `reason` is
`synthesis.interval_not_qualified` with `reason` `percent_skew_too_large` and
its `leftover_bias`. A left-out experiment's `reason` is its own: a refusal keeps
its code, its context and, in `message`, its text.

On the `percent` scale, `average` and `next_experiment` use each unadjusted lift
less its small-sample bias, while an experiment's `estimate` is its own log
ratio; `track_record.percent_corrected` names them. `track_record_table` shows
every effect as a percent change.

`record.to_frame(backend=...)` returns one row per experiment, then an `average`
and a `next_experiment` row (`row_kind`). Its columns are `scale`, `experiment_id`,
`status` (`included` or `left_out`; `available` or `unavailable` on the two
summary rows), `estimate`, `se`, `lower`, `upper`, `measured`,
`probability_increase`, `n_included`, `n_selected`, `reason_code`,
`reason_context` (JSON text), `cautions` (codes joined with semicolons: those
naming the experiment on its row, every caution on the summary rows),
`launch_status` and `launch_date` (ISO text in UTC). A column a row does not use
is null. `increment.tables.track_record_table(record)` shows the record as a
table, with each reason and caution in words.

### Shipped impact

`record.shipped_impact(exposure)` returns a `ShippedImpact`; the
[guide](../guides/track-record.md#what-the-launched-experiments-added-up-to) says
which launched experiments count.

| Field | Meaning |
|---|---|
| `lower`, `upper`, `total` | A 95% range and best guess for the sum over counted experiments of units times true effect, from the record's model of every included experiment. |
| `unadjusted_total` | The same sum of units times measured effect. |
| `unit`, `window`, `label` | The program's randomization unit and observation window; `label` reads "over each account's first 28 days after assignment". The total covers that window once per unit. |
| `rows` | One per experiment of the record that is listed in `exposure` or has a recorded launch: `status` `counted` with `units`, `measured` and `corrected` effect per unit, or `left_out` with `reason`. |
| `cautions` | What the total rests on, each with the experiments or counts it names. |
| `reason` | Why `total`, `lower`, `upper` and `unadjusted_total` are `None`, when they are. |
| `as_of` | The record's date. |

Left-out rows carry `shipped_impact.not_in_exposure` (a recorded launch with no
row), `shipped_impact.not_launched` with `confirmed_at`,
`shipped_impact.units_missing`, or the reason the track record left the
experiment out. Cautions: `shipped_impact.launch_from_exposure` (counted with no
recorded launch), `shipped_impact.launches_not_in_exposure` with the number of
`launches`, `shipped_impact.not_in_record` (ignored IDs),
`track_record.few_experiments` and `shipped_impact.range_includes_zero`. An
unavailable total's `reason` is `shipped_impact.no_units` or the reason the
record's average is unavailable. `increment.tables.shipped_impact_table(impact)`
shows it as a table. On a `percent` record, `shipped_impact` refuses
`model.field.literal` for its `scale`: take the record on the difference scale.

## Report a guardrail that cannot be checked

This example samples assignment independently with probability 0.5, then
declares the same assignment law. Revenue is the primary metric; complaints
are a guardrail. A guardrail checks that the treatment is not worse than
control by more than a margin, here two percentage points of complaint rate
(`margin_abs=0.02`). Treatment-arm complaint values are missing to show how
the result reports a guardrail that cannot be checked.

```python
from random import Random
import warnings

import polars as pl

import increment
from increment.errors import IncrementWarning


rng = Random(7)
n = 500
arms = ["treatment" if rng.random() < 0.5 else "control" for _ in range(2 * n)]
revenue = [max(0.0, rng.gauss(10 + (arm == "treatment"), 4)) for arm in arms]
complaints = [int(rng.random() < 0.04) for _ in arms]
df = pl.DataFrame(
    {
        "user_id": [f"u{i:04d}" for i in range(2 * n)],
        "variant": arms,
        "revenue": revenue,
        "complaints": [
            None if arm == "treatment" else value
            for arm, value in zip(arms, complaints, strict=True)
        ],
    }
)

with warnings.catch_warnings(record=True) as data_warnings:
    warnings.simplefilter("always", IncrementWarning)
    experiment, reader = increment.from_frame(
        df,
        shape="summary",
        unit="user_id",
        group="variant",
        design=increment.Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[
            "revenue",
            increment.MetricSpec(
                name="complaints",
                type="conversion",
                missing="skip",
                preferred_direction="decrease",
            ),
        ],
        plan=increment.AnalysisPlan(
            primary="revenue",
            guardrails=[increment.ExperimentMetric(metric="complaints", margin_abs=0.02)],
        ),
    )
    result = increment.run(experiment, reader)
for warning in data_warnings:
    print(warning.message)
print(increment.render(result, "brief"))
```

The missing-data warning is surfaced above the rendered report, not discarded:
complaint values are missing far more often in one group, so the units that
have a value may not be comparable across groups. The complaints row names the
units it compares in its `population`, and the report keeps the guardrail
unavailable and states what the remaining evidence does and does not establish.

The rendered result keeps unavailable guardrails, checks that were not
completed, and limits on what the data can establish visible. A missing
guardrail is not evidence of safety or no effect. `not_rejected` means no
mismatch was detected; it does not prove the assignment was valid.

## Recover the unavailable guardrail

Repair the source so treatment-arm observations are present, then rebuild and
run the experiment. Here the generated values stand in for the corrected
source; in practice, resolve why observations were missing and choose a
missing-value policy that matches the metric's meaning.

```python
recovered_df = df.with_columns(pl.Series("complaints", complaints))
recovered_experiment, recovered_reader = increment.from_frame(
    recovered_df,
    shape="summary",
    unit="user_id",
    group="variant",
    design=increment.Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
    ),
    metrics=[
        "revenue",
        increment.MetricSpec(
            name="complaints",
            type="conversion",
            missing="skip",
            preferred_direction="decrease",
        ),
    ],
    plan=increment.AnalysisPlan(
        primary="revenue",
        guardrails=[increment.ExperimentMetric(metric="complaints", margin_abs=0.02)],
    ),
)
recovered = increment.run(recovered_experiment, recovered_reader)
print(increment.render(recovered, "brief"))
```

The repaired result has a complaint estimate, and the guardrail's test
rejects: the data show the treatment's complaint rate is not two percentage
points or more above control's. That is all a certified guardrail shows; it is
not proof of no effect. Keep the rendered qualifications when sharing the
result.
