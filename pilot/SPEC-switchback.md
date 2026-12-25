# Slice 3: switchback analysis on the core

**Question.** Can a real advanced feature run on the small core with the same numbers, and how much code has to come with it?

**Why this slice.** Slimming switchback analysis inside today's package, with every visible detail frozen, removed 6% of it. Its own code is about a tenth of what runs during an analysis; the rest is shared machinery. This slice keeps the feature's calculations and replaces the machinery.

## Scope

In: analysing a switchback panel given as a dataframe, for every assignment law today's package supports (independent and shared orders, fixed counts, a coin per window; two or several arms; calendars, forecasts, missing data, contrast references, one-sided tests, guardrail margins); drawing schedules; the assignment diagnostic.

Out, and named in the result: planning and sizing from a pilot (`increment/power/`, 5,955 switchback lines); the warehouse source; saved files, rendered text, portable JSON and the dashboard; health checks; verdict objects.

## Rules

1. The source is `increment` at commit 1c259b6eb. Code that computes or checks something is copied with its function names. Only imports, the way an error is raised, type declarations and result packaging change. Any other change to a function body is listed in the result with its reason.
2. Nothing under `pilot/incr/` imports `increment`. Tests and case generators may, as the reference.
3. Shared machinery is replaced, not copied: errors use `incr.errors`; metrics are declared with `incr.mean`, `incr.ratio`, `incr.conversion` and whatever switchbacks add; the plan becomes keyword arguments; result rows are a plain row type. No Pydantic: a declaration is a frozen dataclass that keeps today's field names and checks.
4. Files that exist under `pilot/incr/` today change as little as possible; every change is listed.
5. Every definition brought from outside the twelve switchback files is recorded in `pilot/switchback-map.md` with where it came from, where it went, its size, and whether anything other than switchbacks uses it in today's package (`shared`) or not (`feature`).

## Public surface, in `incr.switchback`

- `analyze(frame, *, unit, cycle, period, step, timestamp, group, metrics, identification, assignment, contrast_references, schedule, pre_assignment_forecasts, <plan keywords>)`: today's `from_switchback_frame` keywords without `experiment_id`, plus the plan as keywords. The vocabulary lane names the plan keywords after the `AnalysisPlan` fields switchbacks read today and records them in the map. Returns the rows.
- `draw_schedule(...)`: today's `draw_switchback_schedule`, same arguments.
- `diagnose(...)`: today's assignment diagnostic.
- The declarations keep today's names and fields: `SwitchbackAssignment`, `SwitchbackWindow`, `SwitchbackCalendar`, `SwitchbackObservationSchedule`, `IndependentBernoulliOrder`, `SharedScheduleOrder`, `FixedCountOrder`, `BernoulliWindowOrder`, `Randomized`, `UnitCycleTApproximation`, `UnitCycleVarianceEnvelope`.

## Layout

| New file under `pilot/incr/switchback/` | From today's package | Lane |
|---|---|---|
| `declarations.py` | `semantics/assignment.py`, `semantics/unit_cycle.py`, `Randomized`, the switchback parts of `_study.py`, the schedule and calendar declarations | vocabulary |
| `refusals.py` | `_switchback_refusals.py`, `_assignment_refusals.py`, and a small replacement for the `increment.errors` helpers | vocabulary |
| `stats.py` | the statistics containers of `estimation/contrast.py` | vocabulary |
| `plan.py` | what switchbacks read from `MetricSpec`, `AnalysisPlan`, `decision.py` and `estimation/decision_types.py` | vocabulary |
| `contrast.py`, `tails.py` | the rest of `estimation/contrast.py`, the row checks of `estimation/contrast_results.py`, the tail functions they call | inference |
| `unit_cycle.py`, `estimators.py`, `windows.py` | `_unit_cycle.py`, `estimation/switchback_metrics.py`, `estimation/switchback_windows.py` | inference |
| `validation.py`, `observations.py`, `calendar.py`, `frame_metrics.py`, `schedule.py`, `draw.py` | the functions used from `_frame_validation.py`, `_frame_switchback_*.py`, `_switchback_draw.py` | frames |
| `source.py`, `admission.py`, `procedures.py` | `switchback.py` without its planning functions, `_switchback_metric_admission.py`, `_switchback_procedures.py` | source |
| `api.py`, `__init__.py` | new | entry |

The vocabulary lane runs first and fixes the names the other lanes import. Inference, frames and source then run side by side, each on its own files. The entry lane joins them and builds the comparison.

## What must match

The reference is the saved output of 96 public calls on today's package: `cases/switchback_old.json.xz`, produced by `cases/generate/switchback_old.py`.

- **Calls compared.** All except those that only plan or size (expected: 8) and those that only pin an output format (expected: 4). Inside a compared call, the pilot baselines and health checks are left out. The final list and counts go in the result.
- **Per row**, matched by metric and comparison: the estimate, standard error, degrees of freedom, interval, p-value, lift and its interval, control mean, slope, alpha, null, assignment probability, residual p-value and cutoff, refusal probability bound, and every count. A number that is null today is null here.
- **Labels that say which calculation ran** (method, reference, estimand, randomization law, independence grain) match as text.
- **Equality.** The same floating-point value is expected. A difference within 1e-12 relative is reported as a note; anything larger fails.
- **Refusals.** Every input today's package refuses is still refused: as `InvalidArgument` or `InvalidData` where today raises `InvalidRequestError`, as `Unsupported` where today raises `CapabilityError`. Code names are free. The field at fault is named.
- **Draws.** Every drawn schedule is identical for the same seed.
- **Not compared, each counted in the result:** prose, hashes and identifiers, type names, provenance, advisories, verdict objects, and the other views of the same rows.

## How the result is read, fixed before the work

- **It works** if every compared call matches and running them executes at most a third of the statements today's package executes for the same calls.
- **It does not work** if a compared number cannot be reproduced, or if the shared code added for switchbacks (rule 5) is larger than the core is today (1,551 lines).
- Anything between is reported as measured.

## Budgets

- New source under `pilot/incr/switchback/`: at most 14,000 lines. The files it comes from are about 12,000.
- Tests: the comparison of the saved calls. No new test per copied function; a lane proves its files against today's functions with a throwaway script.
- Stop and report: over budget, a new runtime dependency, or a lane that needs a file another lane owns.
