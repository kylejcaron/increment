# Rebuilding the package on the small core: plan

**Spec:** `pilot/REBUILD.md`

**Goal:** Every feature the owner keeps runs on the small core with today's results, meets the scorecard, and is ready for the one switch-over that replaces today's package.

Procedure for one unit: [RECIPE.md](RECIPE.md). Units: [FEATURES.md](FEATURES.md). The user-facing API: [API.md](API.md).

## Who decides

The owner delegated merging and the programme's decisions to the coordinator on 2026-12-25: "you have full permissions to merge and autonomy over decisions (though be sure to utilize independent researchers appropriately to make recommendations) - if you're really unsure you're welcome to pull me in". Each material decision has an independent second opinion, is recorded on the tracker, and is shown on the progress page, where he can overrule it. Two things stay his: a published release, and deleting today's package.

## Scope ledger

| What is built | Source | Confirmed by the owner |
|---|---|---|
| The switchback rewrite branch pushed; one change to the main branch with the adopted standard; the recipe; an answer key for every unit | the proposal of 2026-12-25, steps 1 to 4 | "Yeah let's do it" |
| The plain A/B path redone faithfully with the shared pieces in the core; switchbacks finished | the same, step 5 | "Yeah let's do it" |
| The other units' code | the same, step 6 | "I'm actually giving authorization for the whole rewrite as well assuming that's what you think we should do" |
| Many lanes at once | the owner | "i'm open to massive parallelization if it's an option" |
| The scorecard | the coordinator, for his goal "rapid lean test suite, decoupled, great architecture, easy human API" | the goal; the limits are the coordinator's |
| One API design for all units | the same | the goal; the design was decided under the delegation |
| Landing, freezing the comparison, bringing to the standard | the same | the goal; the steps are the coordinator's |
| A progress page he can read on his phone | the owner | "Any chance you can have a subagent responsible for visualizing the refactor approach and progress in high level steps" |

Decided under the delegation, each open to being overruled:

- **How the rebuilt package replaces today's:** beside it, one switch-over at the end. This replaces the early switchback swap that step 5 of the proposal described.
- **Six things off his list** are not rebuilt as units. Left out: the persistent holdout comparison (never public) and metric trends (a group-by does it). Kept smaller: `simulate` as test data beside each unit's known-truth check; absorption as a categorical covariate in CUPED; custom data sources as dataframe, warehouse or summary input; winsorization as fixed upper and lower caps, with percentile caps retired.

**Landscape.** The API page is the one new public design. Its designer read how `tea-tasting`, Spotify's `confidence`, GrowthBook's `gbstats` and `statsmodels` write the same journeys, and the scope decision read how Statsig, GrowthBook and Confidence cap metrics; both reports are cited on the tracker. The plan otherwise rebuilds what exists.

**Work on today's package while this runs.** Several plans on today's switchbacks were approved before this one (several-arm analysis, coin-flip windows in the warehouse, warehouse forecast adjustment, calendar work). What had reached the main branch by the tag is in the answer key. What lands later is brought over when its unit lands: the unit's reference script is rerun on the newest commit, its differences and any new public call join the unit's scope, and only then does the unit land.

## Constraints on every task

- Today's package at tag `answer-key-2026-12-25` is read and run, never edited. No expected value is changed to match new code.
- A lane owns named files, does not commit, and does not touch the tracker. The coordinator reruns each lane's proof, commits, and merges.
- A lane runs lint, its own proofs and its own tests. The pilot suite runs once per merge into `pilot/rebuild`. `make check` and CI run for a pull request to the main branch.
- Every long run goes through the shared core budget. The number of lanes is what the machine carries: answer keys side by side, code three or four units at a time.
- Pushes run from an idle checkout, because the push hooks set uncommitted changes aside for minutes.
- Reaching the main branch: a pull request with CI green, a branch review with every finding answered, and the coordinator's merge.

**One owner per shared file.**

| File | Owner |
|---|---|
| the core: `pilot/incr/*.py` and the core's own folders | the core lanes (tasks 32 to 34), split by file |
| the shared comparer `pilot/tests/compare_support.py`, the recorder `pilot/cases/generate/_record.py`, `pilot/tests/test_boundaries.py` | the comparer lane (task 31) |
| `pilot/API.md`, `REBUILD*.md`, `CORE.md`, `RECIPE.md`, `pilot/recipe/`, `FEATURES.md`, `pilot/progress/state.json` | the coordinator |
| a unit's script, saved results, note, spec, adapter, tests and code | that unit's lanes, in its own files; units grouped in one task below still have one file set each |

## Tasks

### Task 1: Contributor rules on the main branch
Done: pull request 648, merged as `5faf2694a`.

### Task 2: The recipe
Done: `pilot/RECIPE.md` and `pilot/recipe/`.

### Task 3: The feature map
Done: `pilot/FEATURES.md`; `python pilot/features/_map/verify.py` prints `OK`.

### Task 4: Switchback leftovers
Done: `python tests/switchback_support.py` prints `mismatches: 0`.

### Task 5: The API page
Done: `pilot/API.md`. Passed when a fresh reader given only the page writes the twelve tasks with at most one wrong; round two had one, a call today's package refuses.

### Tasks 6 to 30: Answer keys
Two lanes in turn per unit, by `recipe/reference.md` then `recipe/method.md`. **Waits for:** tasks 2, 3. **Verify, for each unit `U`:** `python pilot/cases/generate/U_old.py compare pilot/cases/U_old.json.xz` prints `0 differences`; the note's recompute command prints no mismatch; ruff is clean on the unit's files. This compares today's package with itself, so it is exact.

| # | Units, one file set each |
|---|---|
| 6 | `plain`, with clustered units and triggered populations |
| 7 | `decisions` |
| 8 | `planning` |
| 9 | `sbplan`: switchback planning by closed form, schedule checks, unit-cycle bounds |
| 10 | `sbplan_sim`: switchback planning by simulation. Seeded through the public argument, so the saved draws compare exactly; the note says which results a different seed would move and by how much |
| 11 | `sb_warehouse`: the switchback warehouse source |
| 12 | `conversion_exact` |
| 13 | `cuped`: estimators and saved evidence |
| 14 | `quantile`; `winsor`; `bayes` |
| 15 | `srm_health` |
| 16 | `encouragement`; `observational` |
| 17 | `assignment`, with bandit weights; `logged_policy` |
| 18 | `segments` |
| 19 | `days` |
| 20 | `custom_comparisons`; `heterogeneity`, with meta-analysis across segments and rollout |
| 21 | `cate_targeting` |
| 22 | `sequential`: registration, state and the tests |
| 23 | `sequential_sizing` |
| 24 | `specification`; `store` |
| 25 | `warehouse_defs` |
| 26 | `warehouse_reader`, with the CUPED warehouse routes |
| 27 | `artifacts` |
| 28 | `sitewide` |
| 29 | `overlap` |
| 30 | `dashboard`: what each view shows, from the same inputs |

### Task 31: The shared comparer
Lift the comparison rules, tally, refusal checks, summary and scorecard timing out of `pilot/tests/switchback_support.py` into `pilot/tests/compare_support.py`; turn the switchback directed tests into saved calls; collect the recorder changes the reference lanes asked for into one pass, with every saved output rewritten and only the intended differences shown. **Waits for:** 4 and all reference lanes. **Verify:** `python tests/compare_support.py switchback` prints `mismatches: 0`; the value-by-value sweep passes; every unit's `compare` prints `0 differences` after the recorder pass.

### Task 32: The core's design
`pilot/CORE.md`: the core's files, the one data structure between reading and computing, how a unit attaches (options, designs, sizing, extra columns) without the core importing units or units importing each other, and which combinations live where. Drafted from part 14 of the plain unit's note, then challenged by an independent reviewer before any code. **Waits for:** 5, 6. **Verify:** every option and design on `pilot/API.md` and every edge in `FEATURES.md`'s dependency column has a row saying where it lives; the reviewer's findings are answered on the tracker.

### Task 33: The core: metrics, plan, `analyze`, results
Units `plain` and `decisions` as core files, to the API page. **Waits for:** 7, 31, 32. **Verify:** the comparer prints `mismatches: 0` for both; the scorecard is on their result page; independent review with a fix round and a re-check.

### Task 34: The core: segments, days and sizing
Units `segments`, `days` and `planning` as core files, side by side in separate files once task 33's contract file exists. **Waits for:** 8, 18, 19, 33 (contract). **Verify:** as task 33.

### Task 35: The standard and contributor rules amended
One small pull request: rule 10 of the engineering standard names `analyze` and the promised names of the API page instead of the builders and `run`; rule 7's base class name is left to the switch-over; `AGENTS.md` "Rebuilding on the small core" says features are rebuilt in parallel beside today's package and replace it once, and what may change in `increment/` meanwhile. **Waits for:** 5. **Verify:** CI green; branch review answered; merged by the coordinator.

### Task 36: Switchbacks finished
`switchback`, `sbplan`, `sbplan_sim`, `sb_warehouse` on the finished core and the API page; the first unit to land. **Waits for:** 9, 10, 11, 33. **Verify:** as task 33, and its reference script rerun on the newest main shows only differences brought over.

### Task 37: Each remaining unit's code
One task per unit, added to the tracker when its note exists, in the order of `FEATURES.md` section 3. **Waits for:** that unit's answer key, 33, and the core pieces it uses. **Verify, for each:** comparer `mismatches: 0`; thousands of random inputs with no mismatch; `pilot/tests/test_boundaries.py` passes; one independent review by someone who wrote none of it, one fix round, one re-check; result page with the scorecard.

### Task 38: Each unit lands, is frozen and brought to the standard
One task per unit. A pull request to main merged by the coordinator; the lasting tests run with today's package unimportable; each change that alters a result listed on the progress page before it is made. **Waits for:** that unit's code. **Verify:** the scorecard's rows measured again after each step, every miss listed with its step.

### Task 39: Preparing the switch-over
A migration table from today's calls to the new ones; a row for every saved format today's package writes (saved runs, results, moments, unit-day artifacts, specifications, decision logs, sequential checkpoints) saying whether the new package reads it, how to re-create it, or that the user finishes on the old release; guidance for a sequential experiment in flight (finish on the pinned release). **Waits for:** 38 for every kept unit. **Verify:** every entry in `docs/reference/saved-formats.md` and every public name of today's package has a row.

### Task 40: The switch-over
Deletes today's package and `pilot/tests/against_today/`, gives the rebuilt package its name, releases. **Owner's.** Not started by the coordinator.

## For the owner, not blocking

- The one taste question on the API page: generic effect, scale and confidence columns in the default table.
- Whether an alpha ships the new API as a labelled preview once the core and switchbacks have landed, so real users try it before every unit conforms. Recommended: yes.
- After every batch of answer keys: one table with each unit's today's size, the note's estimate of the fresh size, what looks like a defect, and what a rewrite would not carry.
