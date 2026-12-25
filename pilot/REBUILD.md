# Rebuilding the package on the small core

## Goal

The owner's words: "Substantially improve the package while keeping its core capabilities for experimentation." And: "We're not trying to lose our main features here."

One feature has been rebuilt this way. Switchback analysis, written fresh from a proven method note, is 3,433 lines against 12,224 and gives today's results on every comparison made (`pilot/RESULT-switchback.md`). Slimming the same code in place removed 6%; copying it unchanged made it larger. This document says how the rest of the package is rebuilt the same way.

## What done means

The owner's words for the new code: "rapid lean test suite, decoupled, great architecture, easy human API."

- Every feature the owner wants kept runs on the core and reproduces today's results on its saved reference and on random inputs, and the rebuilt package has then replaced today's in one release.
- The rebuilt package meets the engineering standard the owner adopted: a small set of names, a narrow default result, few refusal codes, any documented call within its time budget, a fast test lane within two minutes.
- Nothing a feature does today is left out silently. Each omission is a recorded decision with what a user loses, shown on the progress page, where the owner can overrule it.

**What "reproduces" means.** Today's package compared with its own saved output is exact: no difference at all. The new code compared with today's, on saved calls and on random inputs, matches counts, labels, booleans, missing values and refusals exactly, and floats within 1e-9 relative, or 1e-12 absolute near zero. Random inputs come from fixed seeds: about twenty in the kept tests, thousands in the review. A feature that draws random numbers fixes its seed and is compared on the draws themselves.

Reproducing today's results is the first half of a unit, not the whole of it. A unit is done when it has also landed on the main branch beside today's package, its lasting tests run without today's package, and it meets the scorecard below.

## The scorecard

Every unit's result page reports these, measured the same way each time, with the limit beside the number. A limit that is missed is listed with the step that will meet it; it is not hidden and not waived.

| Goal | Measure | Limit |
|---|---|---|
| Rapid tests | seconds for the unit's kept tests on one core | 5 |
| Lean tests | kept test lines, without the saved reference | at most the unit's source lines |
| Tests stand alone | lasting tests that need today's package to run | none; the checks against today's package sit apart and go at the cutover |
| Easy API | public names the unit adds; keywords of its main call; lines of its first example | follows `pilot/API.md`; reported |
| Few primitives | classes; columns of a default result; refusal codes | reported; 12 columns; 30 codes, 50 for the whole package |
| Decoupled | imports from other units | none: a unit imports the core and itself |
| Fast | seconds for every documented call; for the main call, at 1,000 and at 1,000,000 rows | the standard's rule 11: 2 for a planning call and for the main call at a million rows, 10 for any documented example. A call over budget is a defect, listed with its measured time and the step that will meet it |
| Small | source lines and statements against today's | the line fixed in the unit's spec |

The pilot suite carries one check that a unit imports only the core and itself. From the plan's task 41 a required CI job runs the pilot suite, and the lasting tests without today's package, and the repository's layer checks cover the rebuilt package. No other gate is added.

## The human API

Today's calls were copied on purpose in the first rewrite so results could be compared, which gave fifteen keywords and today's class names. Rebuilding every feature that way would reproduce a hard API in a smaller package, with each feature a little different.

So the API is designed once, from the user's side, before the other units' code is written: `pilot/API.md`, a page or two of the code a person writes for the main journeys (a plain A/B test, a covariate, a look during the experiment, a switchback, sizing an experiment, reading a result), with one vocabulary across features. It is tested by giving a fresh reader only that page and a dataset and counting where they stumble. The owner sees the page before units conform to it. Results stay checkable, because the comparison tests reach the new code through an adapter that translates today's calls.

## Finishing a unit

After a unit reproduces today's results:

1. **Land.** Its code, its tests and its guide reach the main branch beside today's package, by one pull request with CI green and its branch review answered, merged by the coordinator. Nothing of today's package changes.
2. **Freeze the comparison.** Its lasting tests become saved cases written in the new API, with expected values taken from today's package, and run without it. The checks that need today's package (the script of today's calls, the adapter, the random comparison) move to one folder that is deleted at the cutover; until then they show when today's package has drifted.
3. **Bring it to the standard.** Its numbers move to the standard's arithmetic and its speed to the limit, each change that alters a result listed for the owner.

## How one feature is rebuilt

`pilot/RECIPE.md` is the procedure and `pilot/recipe/` holds the brief for each lane. In short: save today's results for a script of public calls; write the method down and prove it by recomputing those results by hand; commit a spec with the lines for reading the result; build the comparison tests without reading the implementation; write the code from the note; one independent review, one fix round, one re-check; a result page.

Two rules carry most of the weight:

- **Same behaviour first, better behaviour later.** A rewrite reproduces today's results, oddities included, so that the comparison with today's package can pass. Bringing its numbers to the standard, or correcting an oddity, is a later change of its own, listed for the owner.
- **Today's package is the answer key.** It is the tree at tag `answer-key-2026-12-25`. It is read and run, never edited by this work, and no expected value is changed to match new code.

## Units

`pilot/FEATURES.md` cuts the package into units one agent can hold, with each unit's entry points, files, size and dependencies, and lists the shared machinery that the core replaces. Every file under `increment/` belongs to exactly one unit, to the shared machinery, or to a named remainder.

## The core, and who owns what

The risk in rebuilding many features at once is that each invents its own basics. Switchback analysis already did: it keeps its own plan, row, result and numeric pieces beside the core's. So the pieces more than one feature needs belong to the core lanes, one owner per file, and are written once.

| Piece | Owner | Until the core has it |
|---|---|---|
| Refusal classes, the refusal helper, shared codes | core | a feature uses `incr.errors` and its own codes |
| Metric declarations and their options | core | a feature wraps `incr.mean`, `incr.ratio`, `incr.conversion` |
| The plan: roles, the split of the level, guardrail margins, sides | core | a feature keeps a private copy and lists it as shared-to-be |
| Result rows, the result collection, frames on three libraries | core | the same |
| Numerics every feature uses: t quantiles, intervals, the lift interval | core | the same |
| Reading a dataframe and reading a warehouse | core | the same |
| A feature's own declarations, reduction and estimators | the feature | |

A feature lane does not edit core files. It asks for what it needs through the coordinator, or keeps a private piece and names it in its result. The core lane lifts a piece into the core when a second feature needs it, and both features then use the core's.

The core is built by rebuilding the plain A/B path faithfully. The first pilot of that path was small partly because it left things out and changed conventions; held to today's results it is a unit like any other, and its shared pieces come from it and from the switchback code.

## Order of work

1. **Setup.** The contributor rules on the main branch; the recipe; the feature map.
2. **Answer keys for every unit.** The saved reference and the proven method note. Several agents at once: the work reads today's package and writes only its own unit's files.
3. **The human API page,** tested on fresh readers and challenged by an independent reviewer.
4. **The plain path and the core,** by one lane, to that page. **Switchbacks finished** (power analysis, warehouse reading) by another and brought to that page; the first unit to land on the main branch.
5. **The other units' code,** three or four at a time, each on its own branch from the integration branch `pilot/rebuild`, merged back by the coordinator when its tests pass.
6. **Each unit finished:** landed, its comparison frozen, its numbers brought to the standard.
7. **The cutover,** once: the rebuilt package replaces today's.

Steps 2 and 3 run side by side. The core waits for the API page, its own design and the answer keys it uses; step 5 waits for the core. The plan gives the exact order.

## How the new package replaces today's

Decided by the coordinator under the owner's delegation, with an independent second opinion; he can overrule it. It changes nothing a user has and closes no other choice.

**New beside old, then one cutover.** The rebuilt package grows on the main branch as its own import package, outside `increment/` and never importing it. Today's package and every one of its public calls stay exactly as they are until every kept feature is rebuilt. Then one alpha release deletes today's package, gives the rebuilt one its name, and ships a migration table. A user changes their code once, or pins the last release before it.

Why not feature by feature: today's features cannot be removed one at a time. Shared files import each feature's classes at the top (`increment/_evidence_dispatch.py`, `increment/readouts/_contrast_scope.py` and fifteen more for switchbacks alone), only two of the 31 units stand alone, and a rebuilt feature lacks rendering, saving and the dashboard until those units exist. Why not keep today's calls as wrappers around the new code: a wrapper has to return today's result classes, columns and refusal codes, which is the bulk the rebuild removes, and the repository asks for deprecation periods only from 1.0.0.

What this costs: both packages and both test suites sit in the repository until the cutover, and a change to today's package after a unit is rebuilt has to be made in the new code too. The saved reference scripts show what was missed.

What would change it, and only the owner knows: someone outside depending on today's calls or saved files (then today's modules stay for one release after the new API is whole); wanting the new API usable before it is complete (then it ships as a labelled preview under a name he picks).

## What stays with the owner

The owner delegated merging and the programme's decisions to the coordinator on 2026-12-25, asking for an independent second opinion on the material ones. Each decision is recorded on the tracker and shown on the progress page, where he can overrule it: what a rewrite does not carry, behaviour that looks like a defect, public names and conventions. Still his alone:

- A published release.
- The cutover: its version number, the final import name, and deleting today's package.

## Verification

- A lane runs lint, its own files' checks and its own proofs. It does not run the whole suite.
- The coordinator runs the pilot suite on `pilot/rebuild` after each merge, reruns each lane's reproduce and recompute commands before committing its work, and reads the automatic commit reviews at each task boundary.
- `make check` runs only for a pull request to the main branch.

## Risks

| Check | What can go wrong | What is done about it |
|---|---|---|
| First use | Users see nothing until the cutover | By choice: nothing of theirs breaks until then. The owner can ship the new API early as a preview |
| Real numbers | 31 units, two lanes each for an answer key, thirty to sixty minutes a lane; one twelve-core machine | Every run goes through a shared core budget, one command per slot; each lane's deliverable is checked by rerunning one command |
| Routine noise | The main branch keeps changing under other work | References are saved at the tag. A reference script rerun on a newer commit lists exactly the behaviour to bring over |
| Not proven is not broken | A unit misses its size line | It is reported as measured, with the step that will meet it; it is not dropped |
| Recovery | A rewrite goes wrong | Each unit is one folder on a branch, landed by one pull request; before the cutover, deleting a folder undoes it |
| Many hands | Lanes collide, or each builds its own basics | Separate files per lane, one integration branch, one owner for each core file |
| Usual way | A big rewrite replaces a working system in one step | Replace piece by piece, each checked against the old system while it still runs |
