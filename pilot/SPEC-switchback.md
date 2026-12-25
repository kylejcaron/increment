# Slice 3: switchback analysis, written fresh on the core

**Question.** Written fresh from the method on the small core, how small is switchback analysis, does it give today's results, and what has to be left out?

**Why this slice.** The same feature has been measured two other ways. Slimmed inside today's package with every visible detail frozen it lost 6%. Copied unchanged onto the core it grew 25% and needed more shared code than the core holds. Only fresh writing has made anything smaller so far, and only on the simple path.

## Scope

In: analysing a switchback panel given as a dataframe, for every assignment law today's package supports (independent and shared orders, fixed counts, a coin per window; two or several arms; calendars, forecasts, missing data, contrast references, one-sided tests, guardrail margins); drawing schedules; the assignment diagnostic.

Out, and named in the result: planning and sizing from a pilot; the warehouse source; saved files, rendered text, portable JSON and the dashboard; health checks and the assignment-integrity columns; verdict objects.

## Rules

1. The code is written from [switchback-method.md](switchback-method.md), which states the method and is checked by recomputing saved rows by hand. Today's code may be read to settle what a rule is. Its function bodies are not copied; "Rule 1, made precise" below says what that means where a published procedure fixes every step.
2. Nothing under `pilot/incr/` imports `increment` or Pydantic. No new runtime dependency.
3. It builds on the core: `incr.errors`, `incr.mean`, `incr.ratio`, `incr.conversion`, and the core's result conventions. Lines added or changed in existing core files count as switchback lines.
4. Today's switchback results are the target. Where the pilot's conventions differ from today's switchback output, switchbacks follow today's output.
5. Nothing in scope is dropped to save lines. Every behaviour the new code does not carry is listed in the result with what a user loses.
6. A refusal is one of `InvalidArgument`, `InvalidData`, `Unsupported` or `OutOfRange`, names the field and value at fault and the way forward, and survives pickle. At most 30 codes for all of switchbacks.

## Public surface, in `incr.switchback`

```python
analyze(frame, *, unit, cycle, group, period=None, step=None, timestamp=None,
        assignment, identification, metrics,
        contrast_references=None, schedule=None, pre_assignment_forecasts=None,
        alpha=None, alternative=None, primary=None, secondaries=None, guardrails=None) -> Result
diagnose(frame, *, <the same data and declaration keywords>) -> Diagnostic
draw_schedule(...)   # the arguments of today's draw_switchback_schedule
metric(base, *, preferred_direction=None, missing="error")   # options on an incr metric
```

- The keywords are today's `from_switchback_frame` keywords without `experiment_id`; the plan is the last five keywords, and giving none of them means no plan, as `plan=None` does today. `unit`, `cycle`, `group`, `assignment` and `identification` may be omitted when a drawn schedule passed as `schedule` supplies them, as today.
- `metrics` takes `incr.mean`, `incr.ratio` and `incr.conversion` metrics (a `covariate` is the forecast column), `metric(...)` results, or a `{name: type}` mapping.
- The declarations keep today's names and fields: `SwitchbackAssignment`, `SwitchbackWindow`, `SwitchbackCalendar`, `SwitchbackObservationSchedule`, `IndependentBernoulliOrder`, `SharedScheduleOrder`, `FixedCountOrder`, `BernoulliWindowOrder`, `Randomized`, `UnitCycleTApproximation`, `UnitCycleVarianceEnvelope`. A guardrail is a mapping such as `{"metric": "converted", "margin_abs": 0.2}`.
- `Result` holds one row per metric and treatment arm. `to_dicts(detail)` and `to_frame(detail, backend)` give the rows with `detail="default"` (at most 12 columns) or `"full"`. In full detail each row carries the columns listed under "What must match", under today's names. `Diagnostic` exposes today's diagnostic fields as attributes and `as_dict()`. `Result.advisories` and the exported warning class `ReliabilityWarning` carry today's reliability notes, as "Added after the review" describes.

## What must match

The reference is the saved output of 96 public calls on today's package: `cases/switchback_old.json.xz`, produced by `cases/generate/switchback_old.py`.

- **Calls compared: 86.** Left out, six that only plan or size (`doc.refusal_probability_two_arm`, `doc.size_from_pilot`, `doc.several_arms_sizing`, `doc.power_curve`, `doc.refusal_probability_several_arms`, `doc.window_baseline_from_history`) and four that only pin an output format or another workflow (`read.experiment_json`, `read.other_workflows`, `read.portable_and_tables`, `read.rendered_text`). A call that mixes a readout with sizing is compared on its readout. Inside a compared call, pilot baselines and health checks are left out.
- **Rows** are matched by metric and treatment arm; the number of rows must agree. Compared columns:
  - results: `estimate`, `standard_error`, `dof`, `lb`, `ub`, `p_value`, `stat_sig`, `lift`, `lift_lb`, `lift_ub`, `mean_control`, `mean_slope`, `alpha`, `effective_alpha`, `null_abs`, `residual_p_value`, `residual_cutoff`, `refusal_probability_upper`, `probability_ct`, `treatment_probability`;
  - counts: `n_units`, `n_cycles`, `n_blocks`, `ct_cycles`, `tc_cycles`, `minimum_cycles_per_unit`, `maximum_cycles_per_unit`, `periods_per_cycle`, `treated_periods`, `retained_steps`, `washout_steps`, `observation_steps`, `carryover_order`, `control_windows`, `treated_windows`, `assigned_control_windows`, `assigned_treated_windows`, `excluded_units`;
  - labels: `metric`, `metric_type`, `treatment_group`, `control_group`, `comparison`, `alternative`, `role`, `method`, `reference`, `estimand`, `randomization_law`, `independence_grain`, `open_side`, `residual_side`, `value_scale`, `point_available`.
- **The diagnostic:** every saved field except `integrity_failures`.
- **Equality.** Floats within 1e-9 relative, or 1e-12 absolute near zero. Counts, labels and booleans exact. A number that is null today is null here, and the reverse; the wording of a reason is free.
- **Refusals.** Every input today's package refuses is still refused: `InvalidArgument`, `InvalidData` or `OutOfRange` where today raises `InvalidRequestError`, `Unsupported` where today raises `CapabilityError`. A declaration today's package refuses while it is constructed (a Pydantic `ValidationError`, which has no code) is refused here in one of the same three classes, naming the field. Code names are free. A sub-case that cannot be written in the new surface at all (an option the surface does not have) is counted separately as not expressible.
- **Draws.** Every drawn schedule is identical to today's for the same seed, on polars, pandas and pyarrow. The draw procedure is a published, versioned procedure; it is implemented again, not copied.
- **Not compared, each counted in the result:** every other saved column and view, prose, hashes and identifiers.

Beyond the saved calls, random panels for every law are run through today's package and the new code and compared by the same rules.

## How the result is read, fixed before the work

New source is every line under `pilot/incr/switchback/` plus every line added or changed in existing `pilot/incr/*.py` files. Today the same job takes 12,224 lines in 17 files.

- **It works** if every compared call matches and the new source is at most 4,000 lines. A difference shown with evidence to be a defect in today's package does not count against it; it is listed.
- **It does not work** if the new source passes 8,000 lines, or today's results can only be reached by copying today's function bodies, or a law or metric kind in scope cannot be carried. Code that follows a procedure stated in the method note and ends up the same as today's is listed in the result and is not copying.
- Anything between is reported as measured.

## Tests and budgets

- Kept tests: one case per compared call against the saved reference, a small seeded batch of random panels against today's package, and the directed cases added after the review, compared live with today's package. All are written by a lane that does not read the implementation, proven first against a stand-in built on today's package, and count toward the test-length budget. No test per function.
- Test code is at most as long as the new source.
- Stop and report: new source over 8,000 lines, or a new runtime dependency.
- Recorded, not judged: seconds for one typical call on both packages.

## Added after the independent review

The review found things the comparison did not look at. They are added to what must match; nothing above is relaxed, and the lines for reading the result are unchanged.

- **Reliability notes.** Today a result says when its interval may be unreliable: the advisory `approximate_t` with the reference it concerns, and the warnings `few_minority_windows` and `excluded_units`. Here `Result.advisories` is a tuple of `{"code": ..., "reference": ...}` mappings, and `analyze` emits a `ReliabilityWarning` with a `code` attribute, in the same cases as today. Codes, references and cases are compared; wording is free.
- **Reasons.** A row's `reason` begins with today's failure reason code, and `relative_unavailable_reason` equals today's.
- **Refusals** carry a non-empty way forward.
- **Directed cases.** Each behaviour the review showed the tests could not see gets a case compared live with today's package: zero-fill on a ratio, a one-sided plan against a metric's direction, a schedule drawn under another assignment, a negative control level, an envelope with `alternative="less"` and its split bound, weak denominators, an event exactly at the calendar's end, very small outcomes, a one-sided level of 0.5 or more, an unsupported pair under a shared several-arm coin, boolean and decimal columns in the wrong metric kind, blank metric names, a wrong object as a contrast reference, numpy numbers in a pandas object column, and one unit whose only unadjusted metric is unobserved.
- **Declarations convert what today converts** without loss: whole-number floats for counts, `Decimal` and numeric text for probabilities, allocations, levels and margins, and ISO text for a calendar's start and step.
- **Rule 1, made precise.** Where a published procedure fixes every step (drawing a schedule, exact rounding, the tail bounds), the method note states the procedure and its constants, and the code follows the note. The result names the functions that end up the same as today's.
