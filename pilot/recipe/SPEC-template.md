# Spec: `{feature}`, written fresh on the core

<!-- Written by the coordinator after the reference and the method note exist. Committed before any test or code. Replace each <...>; delete these comments. -->
**Question.** Written fresh from the method on the small core, does `{feature}` give today's results, how large is it, and what has to be left out?

## Scope

- In: <what a user does with the feature; every variant, metric kind and option carried>.
- Out, and named on the result page with what a user loses: <each thing left to another unit or not carried>.
- Depends on: <core pieces used; other units that must exist first>.

## Rules

1. The code is written from [method.md](method.md), which is checked by recomputing saved results. Today's code may be read to settle what a rule is. Its function bodies are not copied. Where a published procedure fixes every step, the note states it with its constants, the code follows the note, and the result names the functions that end up the same as today's.
2. Today's results are the target, oddities included. Nothing is fixed here; what looks like a defect is carried and listed.
3. Nothing in scope is dropped to save lines. Every behaviour not carried is listed in the result with what a user loses.
4. Nothing under `pilot/incr/` imports `increment` or Pydantic. No new runtime dependency.
5. It builds on the core and imports only the core and itself. What the core lacks is asked of the core's owner; a private piece kept meanwhile is named in the result as shared-to-be. Lines the core gains for this feature are counted as this feature's.
6. The surface follows `pilot/API.md` and the engineering standard, not today's call shapes. A refusal is one of the core's classes, names the field and value at fault and the way forward, carries a short reason, and survives pickle and deepcopy. New codes, beyond the core's: <list each with the hazard it names; at most N>.
7. The numbers follow today's package, also where that needs exact arithmetic or inputs outside the standard's operating range. Bringing them to the standard is a later step.

## Public surface, in `incr.{feature}`

```python
<signatures of the public calls>
```

The calls are the ones `pilot/API.md` shows for this unit, in its vocabulary: <section of `pilot/API.md`>. Today's keywords, class names and call order are not copied. Whatever today's calls can say that these cannot is listed under "Out" above.

- <what each keyword takes; what may be omitted; how the adapter in the comparison tests turns each of today's calls into these, a mapping for the tests only>
- <the result: one row per what; `to_dicts(detail)` and `to_frame(detail, backend)`; `detail="default"` has at most 12 columns: list them; `"full"` adds the compared columns>
- <reliability notes: where advisories are held, which warning class is emitted>

## What must match

The reference is the saved output of <N> public calls on today's package at tag `answer-key-2026-12-25`: `pilot/cases/{feature}_old.json.xz`, produced by `pilot/cases/generate/{feature}_old.py`.

- **Calls compared: <n> of <N>.** Left out: <which, and why>.
- **Rows** are matched by <key>; the number of rows must agree. Compared columns, under today's names (the adapter maps the new names to them): <numbers>; <counts>; <labels>.
- **Other outputs compared:** <diagnostics, drawn values, state carried between calls>.
- **Equality.** Floats within 1e-9 relative, or 1e-12 absolute near zero. Counts, labels and booleans exact. A number that is null today is null here, and the reverse.
- **Reasons.** A row's reason begins with today's reason code; wording is free.
- **Reliability notes.** The same advisory codes, with what they refer to, and the same warning codes, in the same cases as today.
- **Refusals.** Every input today refuses is refused: <mapping of today's classes to the core's>. Each carries a non-empty field and way forward. Code names are free. A sub-case the adapter cannot express in the new surface is counted as not expressible, and listed.
- **Random procedures.** <identical for the same seed, on each dataframe library; or what is compared instead>.
- **Not compared, each counted in the result:** <other columns and views, prose, hashes, identifiers>.
- **How it is compared.** Beyond the saved calls, a small seeded batch of random inputs for every variant is run through today's package and the new code and compared by the same rules. The rules above are the shared comparer's (`pilot/tests/compare_support.py`) and are the same for every unit. This unit supplies only its adapter, its row key and its compared columns. The tests are written by a lane that reads neither the note nor the code; they first run against the real code at integration, and the review's planted defects are the proof that they fail. No test per function.

## Directed cases

- Directed cases are saved calls, `directed.<name>` in the reference script, covered by the one reference test. More may be appended after this spec is committed, as long as `compare` shows every earlier call unchanged.
- <call id>: <the behaviour it reaches; from the method report (a rule no other saved call reaches), the reference report (a thin spot) or, later, the review>

## How the result is read, fixed before the work

New source is every line under `pilot/incr/{feature}/` plus every line the core gains for it. Today the same job takes <lines> lines in <files> files (<how counted>).

- **It works** if every compared call matches, every variant and metric kind in scope is carried, and the new source is at most <fraction> of today's lines.
- **It does not work** if the new source passes <fraction> of today's lines, or today's results can only be reached by copying today's function bodies, or a variant or metric kind in scope cannot be carried.
- Anything between is reported as measured. These lines are for reading the result. No lane is given a size to meet. The scorecard of `pilot/RECIPE.md` is reported on the result page with its limits. The main call, for its keyword count and timing, is <name>.

## Files and owners

| Part | Files | Written by |
|---|---|---|
| contract | `pilot/incr/{feature}/types.py` | <part> |
| <part> | <files> | <lane> |
| note | `pilot/features/{feature}/method.md` | <the part that corrects it in the fix round> |

## Added after the independent review

<!-- Dated additions only. Nothing above is relaxed, and the lines for reading the result do not change. -->
