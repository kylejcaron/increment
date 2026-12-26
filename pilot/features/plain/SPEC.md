# Spec: the core, and the plain comparison on it

**Question.** Written fresh from the notes, does the core give today's results for the plain comparison, roles and decisions, and exact conversions; how large is it; and what has to be left out?

## Scope

- **In:** means, ratios and conversions; two or more arms; clusters; roles, margins, selection and the verdict; the arm-size check; missing-value rules; fixed `cap` and `floor`; exact conversions; from a dataframe or a summary the user built. The files are those of [CORE.md](../../CORE.md).
- **Built after it, as core files with their own notes:** segments, days, sizing.
- **Other units:** CUPED, priors, quantiles, custom statistics, encouragement, observational, sequential, switchback, warehouse and artifacts. A saved plain call that needs one is compared when that unit lands, and counted until then.
- **Depends on:** the notes `plain`, `srm_health` (done), `decisions` and `conversion_exact`.

## Rules

1. The code is written from the notes. Today's code may be read to settle what a rule is; its function bodies are not copied. Where a published procedure fixes every step, the result page names the functions that end up the same as today's.
2. Today's results are the target, oddities included, except where [CORE.md](../../CORE.md) lists a ruling. Defects are carried and listed.
3. Nothing in scope is dropped to save lines.
4. Nothing under `pilot/incr/` imports `increment` or Pydantic. No new dependency.
5. The surface is [API.md](../../API.md). A refusal is one of the five classes, names the field, the value and the way forward, and survives pickle and deepcopy.
6. The numbers follow today's package, also where that needs exact arithmetic or inputs outside the standard's range.
7. Data values and unit ids never appear in a refusal.

## What must match

The reference is the saved output of 170 public calls: `pilot/cases/plain_old.json.xz`, from `pilot/cases/generate/plain_old.py`; then `decisions` and `conversion_exact`, and the fixed-cap calls of `winsor`, by the same rules.

- **Calls compared:** every call whose request the API page can express. The rest are counted by reason, and only these reasons are allowed: another unit (named); an internal function a user no longer reaches (`lowlevel.*`); a source of another unit (moments file, artifact, definitions, panel); a today-only object (`experiment_id`, `run_id`, a rendered text, a results store); a today-only spelling whose refusal has no counterpart. A sub-case that cannot be expressed is listed, not skipped.
- **Translation.** Today's metrics that a dataframe plan does not name are written `role="secondary"`; `exploratory_metrics` have no role. In a one-sided call a metric with no role is compared with the one-sided primary row it equals.
- **Rows** are matched by metric, arm and segment; their number must agree. Compared: the shown effect and both the `lift` and `diff` trios, standard errors, degrees of freedom, p-value, level, arm values, units and clusters per arm, conversion counts, scale, side, whether the row was selected, and the verdict on the row.
- **Also compared:** the decision and its reasons, the arm-size check, notes by code, warnings by code.
- **Equality.** Floats within 1e-9 relative, or 1e-12 absolute near zero; the plain note lists the saved values that are rounding noise. Counts, labels and booleans exact. Null only with null.
- **Reasons and refusals.** Every input today refuses is refused, by the class CORE.md's codes give. A row without a number has a reason from `cells.REASONS`. Wording and code names are free.
- **Differences allowed, each listed by call:** the rulings of CORE.md, and faults that `incr.mean(...)` and its siblings now refuse before the call is made.

A seeded batch of random inputs runs through both packages by the same rules: every kind, two to four arms, clusters, roles, margins, sides, missing rules, caps, small counts, polars, pandas and pyarrow.

## How the result is read, fixed before the work

- **It works** if every compared call matches, everything in scope is carried, and the core stays within 6,000 lines before `exact.py`, `segments.py`, `days.py` and `planning.py`.
- **It does not work** if it passes 12,000 lines, or today's results can only be reached by copying function bodies, or something in scope cannot be carried.
- Anything between is reported as measured. No lane is given a size to meet. The scorecard of `pilot/RECIPE.md` goes on the result page; the main call for its timing is the first call of API.md's journey 1.

## Files and owners

| Part | Files | Waits for |
|---|---|---|
| contract | `cells`, `errors`, `metrics`, `design`, `spec`, `numerics`, `_units` | done |
| reading | `reading.py`, `unit_table.py`, `table_checks.py`, `columns.py`, `summary.py` | contract |
| compare | `compare.py` | contract |
| plan | `plan.py`, `sample_ratio.py` | contract; the `decisions` note |
| exact | `exact.py` | contract; the `conversion_exact` note |
| assembly | `result.py`, `analyze.py`, `__init__.py`; removes the pilot's `estimate`, `frame`, `moments`, `result` | the four above |
| judge | `pilot/tests/compare_support.py`, `plain_support.py`, `test_plain_reference.py`, `test_plain_random.py` | this spec; reads no code and no note |
