# Rebuilding the package on the small core: plan

**Spec:** [REBUILD.md](REBUILD.md). **Procedure for one unit:** [RECIPE.md](RECIPE.md). **Units:** [FEATURES.md](FEATURES.md).

## Scope ledger

| What is built | Source | Confirmed by the owner |
|---|---|---|
| Push the switchback rewrite branch | step 1 of the proposal of 2026-12-25 | "Yeah let's do it" |
| One change to the main branch: the adopted standard in the contributor rules, the rules that force bloat dropped, the block on deleting tests removed, the answer-key commit pinned | step 2 | "Yeah let's do it" |
| The recipe written down | step 3 | "Yeah let's do it" |
| An answer key (saved results and a proven method note) for every unit | step 4 | "Yeah let's do it" |
| The plain A/B path redone faithfully with the shared pieces in the core; switchbacks finished. The proposal also said switchbacks would be swapped into the package as the first feature; the plan now lands them beside today's package instead (see below), which he has not confirmed | step 5 | "Yeah let's do it" |
| The other units' code, three or four at a time | step 6 | "I'm actually giving authorization for the whole rewrite as well assuming that's what you think we should do" |
| A scorecard on every result page, the API designed once from the user's side, three finishing steps, one import check | the coordinator's answer to "I want this new code to be great: rapid lean test suite, decoupled, great architecture, easy human API" | the owner's goal in his words; the means are the coordinator's and are his to change |

On 2026-12-25 the owner delegated merging and the programme's decisions to the coordinator, with an independent second opinion on the material ones; a published release and deleting today's package stay his. Decided since, each with its second opinion on the tracker and shown on the progress page for him to overrule:

- **How the rebuilt package replaces today's:** beside it, one cutover (see the spec). This replaces the early switchback swap he had confirmed.
- **Six things off his list:** none is rebuilt as its own unit. Left out: the persistent holdout comparison (never public) and metric trends (a group-by does it). Kept smaller: `simulate` as test data beside each unit's known-truth check, with no public names; absorption as a categorical covariate in CUPED; custom data sources as dataframe, warehouse or summary input; winsorization as fixed upper and lower caps, with percentile caps retired.

No landscape: the plan rebuilds what exists and adds no capability. The user's path does not change until the cutover; `pilot/API.md` is where the new path is designed.

## Constraints on every task

- Today's package at tag `answer-key-2026-12-25` is read and run, never edited. No expected value is changed to match new code.
- A lane owns named files, does not commit, and does not touch the tracker. The coordinator reruns each lane's reproduce and recompute commands, commits, and merges into `pilot/rebuild`.
- A lane runs lint, its own proofs and its own tests. The pilot suite runs once per merge into `pilot/rebuild`. `make check` runs only for a pull request to the main branch.
- At most four lanes at once on this machine. With six, the load was three times the core count.
- Nothing reaches the main branch except by a pull request the owner merges.
- Shared files have one owner: the core (`pilot/incr/*.py`) and `pilot/cases/generate/_record.py` belong to the core lane; `pilot/RECIPE.md`, `pilot/recipe/`, `pilot/REBUILD*.md` and `pilot/FEATURES.md` to the coordinator. A unit's files live under `pilot/features/<unit>/`, `pilot/cases/`, `pilot/incr/<unit>/` and `pilot/tests/test_<unit>_*.py`, so two units never edit one file.

## Tasks

Each answer-key task is two lanes in turn, by the recipe's `reference.md` and `method.md`: first the script of public calls with today's saved results, then the method note proven by recomputing them. It is checked by `python pilot/cases/generate/<unit>_old.py compare pilot/cases/<unit>_old.json.xz` printing no differences, and by the note's recompute command printing no mismatch. Code tasks are written into this table when their unit's note exists, since the note sizes them.

| # | Task | Units | Waits for |
|---|---|---|---|
| 1 | Contributor rules pull request | | |
| 2 | Recipe | | |
| 3 | Feature map | | |
| 4 | Switchback leftovers | `switchback` | |
| 5 | The human API page, tested on a fresh reader | | |
| 6 | Answer key | `plain`, with clusters and triggered populations | 2, 3 |
| 7 | Answer key | `decisions` | 2, 3 |
| 8 | Answer key | `planning` | 2, 3 |
| 9 | Answer key | `switchback-planning`: closed forms, schedule checks, unit-cycle bounds | 2, 3 |
| 10 | Answer key | `switchback-planning`: simulation from a pilot | 2, 3 |
| 11 | Answer key | `switchback`: the warehouse source | 2, 3 |
| 12 | Answer key | `conversion-exact` | 2, 3 |
| 13 | Answer key | `cuped`: estimators and saved evidence | 2, 3 |
| 14 | Answer key | `quantile`, `winsor`, `bayes` | 2, 3 |
| 15 | Answer key | `srm-health` | 2, 3 |
| 16 | Answer key | `encouragement`, `observational` | 2, 3 |
| 17 | Answer key | `assignment`, `logged-policy` | 2, 3 |
| 18 | Answer key | `segments` | 2, 3 |
| 19 | Answer key | `days` | 2, 3 |
| 20 | Answer key | `custom-comparisons`, `heterogeneity` | 2, 3 |
| 21 | Answer key | `cate-targeting` | 2, 3 |
| 22 | Answer key | `sequential`: registration, state and the tests | 2, 3 |
| 23 | Answer key | `sequential`: sizing | 2, 3 |
| 24 | Answer key | `specification`, `store` | 2, 3 |
| 25 | Answer key | `warehouse`: definitions and the panel in SQL | 2, 3 |
| 26 | Answer key | `warehouse`: the definitions reader; `cuped` warehouse routes | 2, 3 |
| 27 | Answer key | `artifacts` | 2, 3 |
| 28 | Answer key | `sitewide` | 2, 3 |
| 29 | Answer key | `overlap` | 2, 3 |
| 30 | Answer key | `dashboard`: what each view shows, from the same inputs | 2, 3 |
| 31 | The plain path and the core, to the API page | `plain`, `decisions`, `planning` | 5, 6, 7, 8 |
| 32 | Switchbacks finished: power analysis, warehouse source, brought to the API page | `switchback`, `switchback-planning` | 4, 5, 9, 10, 11, 31, 33 |
| 33 | The shared comparer lifted out of the switchback tests; its directed tests turned into saved cases | `switchback` | 4 |
| 34 | Code for each remaining unit | one task per unit, added when its note exists | 31, 33 and that unit's answer key |
| 35 | Each unit finished: landed on the main branch beside today's package, comparison frozen, brought to the standard | one task per unit | that unit's code, 33 |

Order within the answer keys: 6 to 11 first, since the core and the first unit to land wait on them; then 12 to 17, which the feature map says can be coded beside each other; then the rest.

## Batches for the owner

After every batch of answer keys the owner gets one table: unit, today's size, the note's estimate of the fresh size, what looks like a defect, what a rewrite would not carry. Nothing waits on his answer except leaving something out.
