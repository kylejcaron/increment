# Comparison lane: the kept tests that judge the `{feature}` rewrite

Read `{scratch}/briefs/common.md` first, then `pilot/features/{feature}/SPEC.md`. Its "Public surface", "What must match" and "Directed cases" sections are your contract.

You build the tests before the implementation exists and without ever reading it. Do not read anything under `pilot/incr/{feature}/`, do not read `pilot/features/{feature}/method.md`, and do not read a reviewer's planted-defect scripts, now or later. You judge the new code only through the public surface the spec names.

## You own (create; edit nothing else)

- `pilot/tests/{feature}_support.py`: the adapter, which runs the reference script's calls in today's vocabulary against an implementation of the spec's surface, and the comparison rules.
- `pilot/tests/test_{feature}_reference.py`: one test per compared call, against the saved output.
- `pilot/tests/test_{feature}_random.py`: a seeded batch of random inputs, today's package against the implementation.
- `pilot/tests/test_{feature}_directed.py`: one small case per behaviour under "Directed cases" in the spec.
- Throwaway files under `{scratch}/comparison/`.

No test per function. `pilot/tests/switchback_support.py` shows the form.

## How it has to work

1. **The implementation under test** is the module named by the environment variable `INCR_IMPL_{feature}`, default `incr.{feature}`. If it cannot be imported, every test fails with one clear line. Tests do not skip.
2. **The reference script is run unedited, through the adapter.** Execute `pilot/cases/generate/{feature}_old.py` in a fresh module whose imports from `increment` are answered by stand-ins. A stand-in translates a call in today's vocabulary into the spec's surface, and the new result's names back into today's. The surface follows `pilot/API.md` and is not shaped like today's calls: all the translating is the adapter's work, and nothing may be asked of the new code to make the adapter easier. No expected value appears in the translation. `record` and `flatten` of `pilot/cases/generate/_record.py`, the recorder the script itself uses, produce the new output in the saved format. What the spec leaves out raises a `LeftOut` marker. An option the surface cannot express raises `NotExpressible`, counted per sub-case.
3. **Comparison rules are the spec's "What must match"**, in one function used for saved, random and directed cases. Rows are matched by their key, not by position, and the number of rows is compared. A compared field missing from the new output is a failure, not a skip. Null only matches null (a NaN in a pandas frame is a null). Counts are exact in value; labels and booleans exact with the same type. Everything else in the saved output is tallied as not compared, by category.
4. **Beyond numbers**, compare what tells a user how far to trust or how to repair a result:
   - a row's reason begins with today's reason code, and is null where today has none;
   - reliability notes: the advisory codes with what they refer to, and the warning codes, in the same cases as today (wording is free);
   - refusals: the class by the spec's mapping; a non-empty `field`; a non-empty way forward (`route`); `code`, `field`, `value`, `reason` and `route` survive pickle and deepcopy; the number of distinct codes stays within the spec's limit.
   - Today's validation errors count as refusals. A refusal is judged at the point today raises it (declaration, binding or run). An outcome today that is an uncoded error is left free and tallied by name.
5. **Summary mode.** `cd {worktree}/pilot && {worktree}/.venv/bin/python tests/{feature}_support.py [--json PATH] [CALL ...]` prints one line per call (fields compared, matched, mismatched, sub-cases not expressible, left out by design, not compared), then totals and every mismatch as `call, field, saved, new`, and exits 1 on any mismatch. Run it as a file: `-m tests.…` finds the repository's own `tests` package.
6. **Random inputs.** A seeded recipe builds each input once and runs it through today's package and through the implementation; both outputs go through the same comparison, including "today refuses, so this must refuse". Cover every variant, metric kind and option the spec lists, missing values, and each dataframe library. The suite runs a small batch that takes seconds; the environment variable `INCR_RANDOM_CASES` raises the count. Report, for the default batch and for a batch of 300, how many inputs today analysed, how many had unavailable rows and how many it refused.
7. **Directed cases.** A few lines of input each, run on both packages and compared by the same rules. No expected value is written by hand.
8. **Scorecard mode.** With `--scorecard` the same file prints what `pilot/RECIPE.md` asks of it: the distinct refusal codes over the compared calls, the columns of a default result, and the seconds of one call of the unit's first documented example grown to 1,000 rows (median of seven) and to 1,000,000 rows (one run), on today's package and on the implementation. Recorded, not asserted.
9. **Built to be frozen.** After the swap the adapter, the old script and the live comparisons are deleted, and the comparison is kept as saved cases in the new API. So keep the translation in one place, and let every case be recordable as the new-API call with today's output.

## Prove the tests before the implementation exists

Write a throwaway stand-in implementation of the spec's surface on top of today's package, under `{scratch}/comparison/standin/`, with a switch (an environment variable) that plants one defect.

- With `INCR_IMPL_{feature}` naming the stand-in, every reference, random and directed test passes. A failure is a defect in your stand-ins or rules: fix it.
- **Planted defects, one at a time. Each must fail and name the field:** an estimate changed just beyond the tolerance (and one just inside, which must pass); a row dropped; a refusal turned into a result; a drawn value changed, if the feature draws; an advisory dropped; a warning dropped; a reason nulled; a refusal with an empty field; one with an empty way forward; one that cannot be pickled; more codes than the limit; and, for every directed case whose defect can be imitated from outside, that defect.
- **Sweep.** Change saved values one at a time (floats just beyond the tolerance, counts by one, labels, nulls, booleans, refusal classes) and compare with the stand-in's output. Every change must be reported; changes inside the tolerance must be accepted.
- Record, by wrapping the stand-in, **the surface the reference calls actually use**: every keyword, attribute and method read on a result, a diagnostic and each declaration.

## Report, at `{scratch}/reports/comparison.md`

- Files and line counts; each command with its last line.
- Totals from the summary under the stand-in: calls, fields compared by kind, sub-cases not expressible, left out by design, not compared by category.
- Every sub-case not expressible, with the option involved and what today does.
- The planted defects with the result and the field named; directed cases that have no planted defect.
- The surface the reference calls use, in full: the code lanes build from it.
- Each place the spec was open, and the reading you took.
- Anything today's package does on these calls that the spec neither compares nor leaves out by name.
