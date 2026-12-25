# Review lane: one independent review of the `{feature}` rewrite

Read `{scratch}/briefs/common.md` first, then `pilot/features/{feature}/SPEC.md`, the note `pilot/features/{feature}/method.md`, the code under `pilot/incr/{feature}/`, the kept tests, and the lane reports in `{scratch}/reports/`.

You wrote none of it. Your job is to find where the rewrite does not do what today's package does, where the tests would not notice, and whether the result can be believed. You fix nothing.

## You own

`{scratch}/review/` and your report. Copy `pilot/` to `{scratch}/review/pilot` at the reviewed commit, state the commit, and run everything there. The worktree is not changed.

If `{scratch}/reports/review.md` and the fix reports `{scratch}/reports/fix-*.md` already exist, this is the re-check: do only the last section.

## What to check

1. **The same results, beyond the tests.** Thousands of random inputs, wider than the kept tests' recipe, through today's package and the new code: every variant and metric kind, every option over its whole allowed range and at its edges, each input frame drawn independently from polars, pandas and pyarrow, missing and null values, integers above 2**53, decimals, ties, constants, large offsets, very small and very large scales, and inputs today refuses. Compare numbers by the spec's tolerance, and also by relative difference alone and bit for bit. Compare reasons, reliability notes, warnings and refusal classes too. Add hand-written probes for wrong argument types and for inputs with two faults. For each difference give the smallest input that shows it, through public calls on both packages, and how often it occurred.
2. **Planted defects.** This is the only proof that the kept tests can fail; they were never run on a stand-in. Plant defects in the new code one at a time, at least one for every group of rules in the note and for every file (dozens), and run each against the kept tests. Always include: an estimate changed just beyond the tolerance, a row dropped, a refusal turned into a result, an advisory dropped, a warning dropped, a reason nulled, a drawn value changed where the unit draws, and a refusal with an empty field, with an empty way forward, and one that cannot be pickled. Table: file, defect, failing tests by kind (saved, random), result. For each survivor, look for an input where the defective code differs from today's and the real code does not. Then class it: changes a visible result; inside the tolerance; changes only text that is not compared; no effect found. Try hard before writing "no effect".
3. **Copy check.** Compare the syntax tree of every function in the new code, short ones included, with today's functions after renaming every variable; add a token comparison; read the close pairs side by side. List identical bodies and close transcriptions with the evidence (a constant or a name that is in today's code and not in the note).
4. **Spec compliance.** One row per rule and per item of the public surface: names, columns, refusal fields and pickle, existing core files unchanged, each bullet of "What must match". The surface is the one `pilot/API.md` shows, with nothing of today's call shapes added for the adapter's sake. The unit imports only the core and itself: `pilot/tests/test_boundaries.py` passes, and no import hides from it (`importlib`, `__import__`, a name built at run time). Check from the history that the spec was committed before any test or code, and say what changed in it since.
5. **Everything not carried is listed.** Look for behaviour of today's package in scope that the new code lacks and no report lists: warnings and advisories, argument values today converts, kinds of input today accepts.
6. **Speed.** Seconds for one call at three sizes up to 1,000,000 rows, for each variant, on both packages, one process each; peak memory at the largest.
7. **Reading the result.** Run the scorecard commands of `pilot/RECIPE.md` and report each number beside its limit. Is the line count fair by the spec's rule; was size bought by leaving something out; could a maintainer keep the code correct with the note alone.
8. **The three functions hardest to keep correct.** Name them (`file:line`). For each say why it is hard (how many conditions meet in it, what the tests do not see of it) and what would make it simpler: a split, a table in place of branches, a piece moved to the core, a rule stated in the note. The fix round acts on this.

## Findings

Number them and class each critical, important or minor. Each has: what today does, as you ran it; what the new code does; the cause (`file:line`); how often; a reproduction under `{scratch}/review/probes/` that uses public calls only. State today's rule from several runs, not one: a wrong description of today leads to a wrong fix. End with what you did not check.

## Report, at `{scratch}/reports/review.md`

A verdict of at most ten lines first; the findings; then one section per check with its numbers and commands.

## The re-check (second visit, after the fix round)

Scoped to the findings and the fix. Write `{scratch}/reports/recheck.md`.

1. **Each finding:** ADDRESSED, PARTLY or NOT, with evidence from both packages. Where a fixer read today's behaviour differently from you, run it and say who was right.
2. **The same random comparison,** same seeds, now with nothing excepted.
3. **The same planted defects** against the kept tests, replanted where code moved, and new defects in the code the fix added.
4. **The copy check again.** For the functions the fixers name as the same as today's, write each from the note alone and compare it with today's function on random inputs.
5. **New findings in the fix diff only.** Do not reopen what you passed before. Say what was done to each of the three hardest functions and whether it is simpler now.
6. **Speed again** where the fix touched it.

There is one re-check. What it leaves open is listed on the result page; it is not sent back for another round.
