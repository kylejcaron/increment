# Rebuilding the package on the small core

## Goal

The owner's words: "Substantially improve the package while keeping its core capabilities for experimentation." And: "We're not trying to lose our main features here."

One feature has been rebuilt this way. Switchback analysis, written fresh from a proven method note, is 3,315 lines against 12,224 and gives today's results on every comparison made (`pilot/RESULT-switchback.md`). Slimming the same code in place removed 6%; copying it unchanged made it larger. This document says how the rest of the package is rebuilt the same way.

## What done means

The owner's words for the new code: "rapid lean test suite, decoupled, great architecture, easy human API."

- Every feature the owner wants kept runs on the core, reproduces today's results on its saved reference and on random inputs, and has replaced its old code in the package.
- The rebuilt package meets the engineering standard the owner adopted: a small set of names, a narrow default result, few refusal codes, any documented call within its time budget, a fast test lane within two minutes.
- Nothing a feature does today is left out unless the owner said so for that item.

Reproducing today's results is the first half of a unit, not the whole of it. A unit is done when it has also been swapped in, its comparison scaffolding has been deleted, and it meets the scorecard below.

## The scorecard

Every unit's result page reports these, measured the same way each time, with the limit beside the number. A limit that is missed is listed with the step that will meet it; it is not hidden and not waived.

| Goal | Measure | Limit |
|---|---|---|
| Rapid tests | seconds for the unit's kept tests on one core | 5 |
| Lean tests | kept test lines, without the saved reference | at most the unit's source lines |
| Tests stand alone | kept tests that need today's package to run | none after the swap |
| Easy API | public names the unit adds; keywords of its main call; lines of its first example | follows `pilot/API.md`; reported |
| Few primitives | classes; columns of a default result; refusal codes | reported; 12 columns; 30 codes, 50 for the whole package |
| Decoupled | imports from other units | none: a unit imports the core and itself |
| Fast | seconds for one documented call at 1,000 and at 1,000,000 rows | 2 at a million rows |
| Small | source lines and statements against today's | the line fixed in the unit's spec |

The pilot suite carries one check that a unit imports only the core and itself. No other gate is added.

## The human API

Today's calls were copied on purpose in the first rewrite so results could be compared, which gave fifteen keywords and today's class names. Rebuilding every feature that way would reproduce a hard API in a smaller package, with each feature a little different.

So the API is designed once, from the user's side, before the other units' code is written: `pilot/API.md`, a page or two of the code a person writes for the main journeys (a plain A/B test, a covariate, a look during the experiment, a switchback, sizing an experiment, reading a result), with one vocabulary across features. It is tested by giving a fresh reader only that page and a dataset and counting where they stumble. The owner sees the page before units conform to it. Results stay checkable, because the comparison tests reach the new code through an adapter that translates today's calls.

## Finishing a unit

After a unit reproduces today's results:

1. **Swap.** Its new code replaces its old code in the package, by one pull request.
2. **Delete the scaffolding.** The comparison is frozen into saved cases written in the new API; the script written against today's API, the adapter and the live comparisons with today's package are deleted.
3. **Bring it to the standard.** Its numbers move to the standard's arithmetic and its speed to the limit, each change that alters a result listed for the owner.

## How one feature is rebuilt

`pilot/RECIPE.md` is the procedure and `pilot/recipe/` holds the brief for each lane. In short: save today's results for a script of public calls; write the method down and prove it by recomputing those results by hand; commit a spec with the lines for reading the result; build the comparison tests without reading the implementation; write the code from the note; one independent review, one fix round, one re-check; a result page.

Two rules carry most of the weight:

- **Same behaviour first, better behaviour later.** A rewrite reproduces today's results, oddities included, so that the comparison with today's package can pass. Bringing its numbers to the standard, or correcting an oddity, is a later change of its own, listed for the owner.
- **Today's package is the answer key.** It is the tree at tag `answer-key-2026-12-25`. It is read and run, never edited by this work, and no expected value is changed to match new code.

## Units

`pilot/FEATURES.md` cuts the package into units one agent can hold, with each unit's entry points, files, size and dependencies, and lists the shared machinery that the core replaces. Every file under `increment/` belongs to exactly one unit, to the shared machinery, or to a named remainder.

## The core, and who owns what

The risk in rebuilding many features at once is that each invents its own basics. Switchback analysis already did: it keeps its own plan, row, result and numeric pieces beside the core's. So the pieces more than one feature needs have one owner, the core lane, and are written once.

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
3. **The human API page,** tested on a fresh reader and shown to the owner.
4. **The plain path and the core,** by one lane, to that page. **Switchbacks finished** (power analysis, warehouse reading) by another, brought to that page, then swapped into the package as the first swap.
5. **The other units' code,** three or four at a time, each on its own branch from the integration branch `pilot/rebuild`, merged back by the coordinator when its tests pass.
6. **Each unit finished:** swapped into the package by its own pull request, its scaffolding deleted, its numbers brought to the standard.

Steps 2 and 3 run side by side. Steps 4 and 5 wait for the API page; step 5 waits for the core.

## Swapping a unit into the package

Not designed yet, and the largest open question. A swap has to decide whether today's public calls keep their names and result shapes and delegate to the new code, or whether the new surface replaces them at once. It is designed on switchbacks, with a second opinion, before the first swap, and that design gets its own section here. The owner merges every swap.

## What stays with the owner

- Merging any pull request into the main branch.
- Approving what a rewrite does not carry, unit by unit, in one table per batch.
- Keeping or correcting behaviour that looks like a defect.
- Public names and conventions.

## Verification

- A lane runs lint, its own files' checks and its own proofs. It does not run the whole suite.
- The coordinator runs the pilot suite on `pilot/rebuild` after each merge, reruns each lane's reproduce and recompute commands before committing its work, and reads the automatic commit reviews at each task boundary.
- `make check` runs only for a pull request to the main branch.

## Risks

| Check | What can go wrong | What is done about it |
|---|---|---|
| First use | Users see nothing for weeks | The first swap, switchbacks, comes in step 3, not at the end |
| Real numbers | About twenty units, two lanes each for an answer key, thirty to sixty minutes a lane; one twelve-core machine | Five or six lanes at a time; each lane's deliverable is checked by rerunning one command |
| Routine noise | The main branch keeps changing under other work | References are saved at the tag. A reference script rerun on a newer commit lists exactly the behaviour to bring over before a swap |
| Not proven is not broken | A unit misses its size line | It is reported as measured and decided by the owner; it is not dropped |
| Recovery | A rewrite goes wrong | Each unit is one folder on a branch; each swap is one pull request |
| Many hands | Lanes collide, or each builds its own basics | Separate files per lane, one integration branch, one owner for the core |
| Usual way | A big rewrite replaces a working system in one step | Replace piece by piece, each checked against the old system while it still runs |
