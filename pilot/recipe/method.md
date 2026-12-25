# Method lane: write down what `{feature}` computes, from today's package

Read `{scratch}/briefs/common.md` first. It names the feature, its guide and today's files.

A fresh implementation will be written from your note by people told not to copy today's code. So the note has to carry the method itself: the formulas, the rules, and when a request is refused. You write no package code.

## You own (create; edit nothing else)

- `pilot/features/{feature}/method.md`: formulas and tables, not prose. Its length is not a target (the switchback note is 594 lines for about 12,000 lines of today's code).
- Throwaway scripts under `{scratch}/method/`.
- You may append directed cases to the reference script and save its output again, as common rule 2 says. Change nothing else in it.

## Sources

- The guide and reference pages, and today's files, named in the common brief, and what those files call.
- The reference script `pilot/cases/generate/{feature}_old.py` and its saved output `pilot/cases/{feature}_old.json.xz`: read it with `lzma` and `json`; key `calls`; each call is a flat mapping of field path to value; floats are stored as `float:<repr>`, fractions as `fraction:n/d`.
- `{scratch}/reports/reference.md`: which of today's code the saved calls never reach, and where they are thin.

If the saved output is not there yet, say so before you start: the proof below needs it.

Scope is the unit as the common brief draws it. What belongs to another unit is described only as far as this feature's results depend on it. For a combination with another unit, state the rule this feature adds and cite today's file for the rest. Say where you drew the line.

## What the note must contain

Cite `file:line` in today's package for every rule (define short keys for the files at the top). Where a document and the code disagree, the code and the saved outputs win. Leave out a part that does not apply and say so in one line.

At the top: the file keys, the notation, a table of **where the documents and the code disagree** (document says, code does, evidence), and a list of **behaviour that looks like a defect** (not fixed; each with evidence).

1. **The data.** Inputs, roles and shapes for each way data comes in; exactly which rows and values count.
2. **Each variant** of the feature (a design, a route, or an option that changes the calculation): every formula from the data of part 1 to the published numbers, and the assumptions the documents state for it. For a test that means the unit of independence, the estimate, the variance, the degrees of freedom and the reference distribution. For a rule applied look after look it means the statistic carried forward, the boundary, the stopping rule and how the confidence set is found.
3. **Each metric kind** on top of that: the estimator and its standard error, or what replaces them.
4. **From estimate to row:** interval, p-value, one-sided forms, nulls and margins, how the level is divided over metrics, arms and looks, the relative effect and its interval, optional references.
5. **State between calls,** if any: what is registered or saved, what the next call checks, what invalidates it, and the exact encoding of anything saved or hashed (order, number format, what is left out).
6. **Unavailable results:** every case where a row comes back with a number missing, which numbers, and the reason recorded.
7. **Refusals:** a table of every condition that refuses, with the exact threshold or test, the kind (wrong argument, bad data, unsupported, out of range), today's class and code, whether it protects statistical validity or is input hygiene, and whether you **ran** it or only **read** it. State which refusal wins when an input has two faults.
8. **Missing data:** absent rows, nulls, values counted as zero.
9. **Random procedures:** the algorithm and how the seed is used, in enough detail to reproduce a draw exactly.
10. **Reliability notes and diagnostics:** every advisory and warning with its code, condition and threshold; every diagnostic field and how it is computed.
11. **Numerical care that changes outputs:** where exact arithmetic, a particular library routine or the order of operations decides a saved value; which saved calls depend on it; what plain float64 would get wrong.
12. **Published procedures.** Where a procedure fixes every step (a draw, a rounding rule, a tail bound, a boundary), name its published source and state it step by step with its constants and why each is what it is, so nobody needs today's code to write it.
13. **Result fields:** one line for each column that is a number, a count or a label.
14. **A proposed clean design** (at most 60 lines): the modules; the one data structure passed from "read the data" to "compute the row", with its fields; what the core (`pilot/incr/*.py`) already offers and what this feature would have to ask of it; a measured or estimated size for each module; where today's lines go.

## Prove the note

1. **Recompute.** `{scratch}/method/recompute.py` recomputes saved results from raw inputs using only what the note says. It does not import `increment` for the computation. It may import the reference script's builders to get the inputs (replace the script's analysis calls by recorders) and may use `fractions`, `decimal`, numpy and scipy. It runs with one command and prints, per call, the rows and numbers compared and the largest relative difference, then a line of totals. Compare every number, count and label that part 13 lists, the reasons of unavailable rows, diagnostics, draws and saved state. A number is reproduced within 1e-12 relative; print the largest difference whatever its size. Where today's value comes from an iterative solver, say what the solver's own tolerance is and compare to that. Cover every saved call that returns results. If you cannot, cover at least every variant, every metric kind, a one-sided form, a margin, each optional reference and a call with unavailable rows, and list the calls left out with the reason.
2. **A number that does not reproduce** means the note is wrong or incomplete. Fix the note, not the tolerance.
3. **The comparison is live.** Show that a quantile off by 1e-12 and a count off by one are reported.
4. **Plain floats.** Repeat the recomputation with float64 in place of each exact step, one step at a time. Report which calls move and by how much. This becomes the list for bringing the feature to the engineering standard later.
5. **Rules no saved call reaches.** For each, append a directed case to the reference script: a call `directed.<name>` whose input reaches the rule. Save it, and recompute it like any saved call. Check that the input really reaches the rule: a level divided over four metrics does not test the level you typed.
6. **Refusals.** Each row of the table is triggered by a saved call, appended if need be (several rows may share one call, as sub-results), or is marked "read, not run". A row read from code is the least reliable part of a note.
7. **Citations.** A script checks that every `file:line` resolves.

## Report, at `{scratch}/reports/method.md`

- What reproduces and to what precision, per group of calls; what does not.
- The directed cases you appended, each with the rule it reaches; the refusal rows run and the rows only read; everything inferred.
- The defect-looking behaviours and the document disagreements, each with evidence.
- What plain floats change.
- Which library routines the last digits depend on.
- Each command with its last line.
