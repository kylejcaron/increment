# Comparison lane: the adapter and the kept tests that judge the `{feature}` rewrite

Read `{scratch}/briefs/common.md` first, then `pilot/features/{feature}/SPEC.md`. Its "Public surface" and "What must match" sections are your contract.

You write the adapter and the tests from the spec, before the implementation exists and without ever reading it. Do not read anything under `pilot/incr/{feature}/`, do not read `pilot/features/{feature}/method.md`, and do not read a reviewer's planted-defect scripts, now or later. You judge the new code only through the public surface the spec names.

## You own (create; edit nothing else)

- `pilot/tests/{feature}_support.py`: the unit's adapter, its row keys and its compared columns. Nothing else.
- `pilot/tests/test_{feature}_reference.py`: one test per compared call, against the saved output. Directed cases are saved calls like the rest (ids `directed.…`), so this one test covers them.
- `pilot/tests/test_{feature}_random.py`: a seeded batch of random inputs, today's package against the implementation.
- Throwaway files under `{scratch}/comparison/`.

No test per function, and no file of directed cases.

## What is shared, and not yours

`pilot/tests/compare_support.py`, owned by the comparer lane, holds everything that does not vary by unit. Import it; do not copy it and do not edit it.

- **Loading.** The implementation under test is the module named by the environment variable `INCR_IMPL_{feature}`, default `incr.{feature}`. If it cannot be imported, every test fails with one clear line; tests do not skip. The reference script `pilot/cases/generate/{feature}_old.py` is executed unedited, with its imports from `increment` answered by your adapter.
- **The rules**, which are the same for every unit: floats within the tolerance, null only with null (a NaN in a pandas frame is a null), counts exact in value, labels and booleans exact with the same type, rows matched by key with their number compared, a compared field missing from the new output a failure and not a skip.
- **Beyond numbers:** a row's reason begins with today's reason code; the same advisory and warning codes in the same cases; a refusal has the class of the spec's mapping, a non-empty `field` and way forward (`route`), survives pickle and deepcopy, and the distinct codes stay within the limit. Today's validation errors count as refusals. An outcome today that is an uncoded error is left free and tallied.
- **The tally** of what was compared, left out by design, not expressible and not compared, by category.
- **Summary and scorecard.** `cd {worktree}/pilot && {worktree}/.venv/bin/python tests/compare_support.py {feature} [--json PATH] [--scorecard] [CALL ...]` prints one line per call, totals and every mismatch as `call, field, saved, new`, and exits 1 on any mismatch. With `--scorecard` it prints the distinct refusal codes, the columns of a default result and the seconds of one documented call at 1,000 and at 1,000,000 rows.

The value-by-value sweep of these rules (change one saved value, see it reported) is run once on the shared module. Do not repeat it. If the module does not exist yet, or cannot compare a kind of output your unit has, stop that part and tell the coordinator. Do not write your own comparer.

## What your support file holds

1. **The adapter.** It answers the names the reference script imports from `increment` with stand-ins. A stand-in translates a call in today's vocabulary into the spec's surface, and the new result's names back into today's. The surface follows `pilot/API.md` and is not shaped like today's calls: all the translating is the adapter's work, and nothing may be asked of the new code to make the adapter easier. No expected value appears in it. What the spec leaves out raises the shared `LeftOut` marker. An option the surface cannot express raises `NotExpressible`, counted per sub-case.
2. **Row keys and compared columns**, from the spec's "What must match": the key that identifies a row; each compared column with its kind (number, count, label); the other outputs compared (diagnostics, drawn values, state carried between calls); the calls left out and why.
3. **One function that builds the input of the unit's first documented example at a given number of rows.** The shared scorecard times it.

Keep the translation in one place. When the comparison is frozen (step 9 of `pilot/RECIPE.md`), each case is kept as the new-API call with today's output and runs without today's package. The script of today's calls, your adapter and the random comparison then move to `pilot/tests/against_today/`, where they show drift in today's package until the cutover deletes them.

## The random test

A seeded recipe builds each input once and runs it through today's package and through the implementation, by way of the adapter. Both outputs go through the shared comparison, including "today refuses, so this must refuse". Cover every variant, metric kind and option the spec lists, missing values, and each dataframe library. The suite runs a small batch that takes seconds; the environment variable `INCR_RANDOM_CASES` raises the count. Report, for the default batch and for a batch of 300, how many inputs today analysed, how many had unavailable rows and how many it refused.

## Before the code exists, and at integration

There is no stand-in implementation. Your tests first run against the real code, when the code lane integrates. The proof that they can fail is the review, which plants defects in the real code. This gives up one thing: a fault in a test and a fault in the code are told apart only at integration.

- **Now:** lint; the tests fail with the one clear import line; the random recipe's inputs run on today's package alone, and its batch statistics above are reported.
- **At integration** the coordinator sends you the failures. Decide each from the spec and from today's output, never from the code. Fix the adapter's; return the rest with the call, the field and the sentence of the spec.

## Report, at `{scratch}/reports/comparison.md`

- Files and line counts; each command with its last line.
- **What the adapter uses of the new surface**, in full: every call, keyword, attribute and method. The code lanes build from it.
- Every sub-case not expressible, with the option involved and what today does.
- What was left out by design and what is not compared, by category.
- Each place the spec was open, and the reading you took.
- Anything today's package does on these calls that the spec neither compares nor leaves out by name.
