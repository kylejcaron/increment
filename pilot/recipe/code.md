# Code lane: `{feature}` written on the core, from the note

Read, in this order: `{scratch}/briefs/common.md`; `pilot/features/{feature}/SPEC.md` (its rules, public surface and "What must match" bind you); `pilot/features/{feature}/method.md` (the method); `{scratch}/reports/method.md` (what the note's author could not confirm); and, when it exists, `{scratch}/reports/comparison.md` (exactly which keywords, attributes and methods the kept tests use).

Also available: the note's recomputation `{scratch}/method/recompute.py`. It was written from the note, not from today's code, so you may reuse its ideas. The kept tests under `pilot/tests/` (`{feature}_support.py`, `test_{feature}_*.py`) may be read and run, never edited.

## You own (create; edit nothing else)

Everything under `pilot/incr/{feature}/`. If this brief came with a first line `Part: <name>`, you own only the files the spec's "Files and owners" table gives that part; import from the other part's files and do not edit them.

## Step 1, before anything else: the contract file

`pilot/incr/{feature}/types.py` is written first, by the part the spec names for it (by you, if you work alone). It holds no calculation:

- the one structure passed from "read the data" to "compute the row", every field typed and documented in one line (what it holds, how exact it is, when it is `None`), including what unavailable rows and reliability notes need from the data;
- what a row needs from the plan (role, level, alternative, null, margin);
- the full-detail row: every compared column of the spec, and the columns of the default result;
- one refusal helper that raises the right `incr.errors` class with `code`, `field`, `value`, `reason` and `route`, and the table of codes with one line each. Use the core's codes where one fits. Refusals must survive pickle (see `incr.errors.IncrError.__reduce__`);
- the order of the stages. Checks that need no data (declarations, plan, references) run before any row is read, so that an input with two faults reports the one today reports.

If you share the step: when `types.py` is written and lint-clean, stop and reply with its path and a five-line summary; continue when told. After that it changes only for a reason you report.

## Step 2: the modules

- **Write from the note.** Today's code may be read to settle what a rule is; when you need to, the note is wrong or silent there, so report the place (the note's author corrects it). Do not copy function bodies from `increment/`, and do not disguise copied code. Where a published procedure leaves no freedom and your function ends up the same as today's, name it in your report.
- **Surface as the spec says.** It follows `pilot/API.md` and the engineering standard: the names it lists, a default result of at most 12 columns, the core's refusal classes, few codes, each refusal naming the field, the value and the way forward. Do not add today's keywords, class names or conveniences to make the comparison easier: translating today's calls is the adapter's job, in the tests.
- **Numbers as today's.** Use exact arithmetic wherever the note says a saved value depends on it, and list each such place in your report.
- **Carry everything the note states**: unavailable rows with their reasons, reliability advisories and warnings, what declarations convert, each dataframe library through narwhals.
- **Plain code.** No layer, option or generality the spec does not ask for. Keep the reading of raw data in one module and the calculation in others.
- **A unit imports only the core and itself.** Take from `pilot/incr/*.py` what is there. Import nothing from another unit's folder under `pilot/incr/`. What the core lacks, ask for (common rule 6); a private piece you keep meanwhile is listed in your report as shared-to-be.

## Acceptance

1. **The kept tests**, when they exist:
   ```
   cd {worktree}/pilot && {worktree}/.venv/bin/python -m pytest tests -q -k {feature}
   cd {worktree}/pilot && {worktree}/.venv/bin/python tests/compare_support.py {feature}
   ```
   Work until the first passes and the second ends `mismatches: 0`. Yours is the first real run of these tests: they were written from the spec and never run on a stand-in, so a failure may be the adapter's fault. Never change a test, the adapter, the shared comparer, the reference script or a saved value. If a failure looks like the test's, report the call, the field and the sentence of the spec to the coordinator at once, and go on with the rest. A failure that comes from another part's files is reported with the call, the field and the structure that shows your side is right.
2. **Your own proofs**, throwaway, under `{scratch}/code/`, each compared with today's package:
   - the note's recomputation with every number computed by your modules: the same totals, largest difference 0, or say which numbers differ and by how much;
   - a refusal check: for each refusal your files raise, an input that triggers it, today's package refusing the same input, the class by the spec's mapping, and a pickle and deepcopy round trip;
   - a larger random batch than the kept tests run, reporting any float that differs at all;
   - the data structure built from the same input on polars, pandas and pyarrow is equal field by field;
   - inputs with two faults: the same refusal class as today.
3. `{worktree}/.venv/bin/python -m pytest tests/test_boundaries.py -q` passes from `{worktree}/pilot`: nothing in your files imports today's package or another unit. It reads the source, so also check that `import incr.{feature}` loads no `increment` or `pydantic` module. Lint is clean. The whole pilot suite passes.

## Report, at `{scratch}/reports/code.md` (`code-<part>.md` if you have a part)

- Files and line counts, beside the note's estimate, and where the difference went. This is a measurement; nothing was to be shortened to meet it.
- Each command with its last line.
- The code table: code, class, where raised, what it covers, today's code.
- Every behaviour of today's package in scope that your files do not carry, with what a user loses.
- What you carried although it looks like a defect.
- Where the note was wrong or silent, with the case you ran.
- Functions that are the same as today's because the procedure fixes them, by name.
- Where exact arithmetic is used and which results need it.
- What you asked of the core, and each private piece that is shared-to-be, with its lines.
- The scorecard numbers of `pilot/RECIPE.md` that your files decide: commands D, E and F.
