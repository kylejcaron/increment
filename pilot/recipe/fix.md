# Fix round for the `{feature}` rewrite

Read `{scratch}/briefs/common.md` first. Then the review, `{scratch}/reports/review.md` (numbered findings, each with a reproduction under `{scratch}/review/probes/`), and `pilot/features/{feature}/SPEC.md`: its last section, "Added after the independent review", binds you.

There is one fix round and one re-check after it. Fix what is yours completely; what you cannot fix, list.

## Your part

The first line of this brief, `Part: <name>`, says which files are yours:

- `Part: code`: the note `pilot/features/{feature}/method.md` and everything under `pilot/incr/{feature}/`. Where the spec's "Files and owners" table splits the code, the part named there, and the note belongs to the part the table gives it to.
- `Part: tests`: `pilot/tests/{feature}_support.py` and `pilot/tests/test_{feature}_*.py`, and you may append directed cases to the reference script (common rule 2). You still do not read the note, the implementation or the reviewer's planted-defect scripts. You may read the review report and the probe scripts that call both packages through public calls only. The shared comparer `pilot/tests/compare_support.py` is not yours: a rule it lacks goes to the coordinator.

Without that line, ask which part you are before you start. The other part works at the same time; do not edit its files.

Your findings are those whose cause the review places in your files, and those the spec's new section assigns to the tests.

## For each finding, code part

1. **Run it first.** Run the reproduction on today's package and on the new code. Then run today's package on a few neighbouring cases. The review's wording of today's rule can be wrong; the fix follows what today does, not the wording. Say so in your report where they differ.
2. **Note first.** If the note was wrong or silent, correct the note from what you ran, then write the code from the corrected note.
3. **A check that fails before and passes after.** A throwaway script under `{scratch}/fix/` that compares today's package with the new code on the finding's cases. Keep its output from before the fix (run it on a copy of your files as they were).
4. **Copied code.** Make the note sufficient first: state the procedure, its constants and why they are what they are. Then write the function again from that statement. Do not disguise code to look different. Where the procedure leaves no freedom and the function stays the same as today's, name it in your report.
5. **Match today, also where the new behaviour seems better.** A refusal that disappeared comes back; an oddity is reproduced. Only where matching would mean copying an accident of today's code that the note cannot state as a rule, leave the difference, and list it for the owner with the evidence that today is the one in error.
6. **Nothing is left out to save lines.** If something cannot be carried, list it with what a user loses.
7. **Where parts meet.** If a fix changes what another part calls, write the new signature into your report as soon as it is settled, before the rest of your work, and tell the coordinator.
8. **The three hardest functions.** The review names the three functions hardest to keep correct and what would make each simpler. For each one in your files, make that change, or a better one. Results must not move: your earlier proofs and the kept tests show it. If a function cannot be made simpler, say why in one paragraph.

## For each addition, tests part

1. Add to your adapter, row keys and compared columns what the spec's new section adds to "What must match".
2. For each behaviour the review showed the tests could not see, append one directed case to the reference script, built from the reviewer's own input, and save it. It is a saved call like the rest; no expected value is written by hand.
3. The proof that an addition can fail is the review's planted defect, as for every other test: the re-check plants the same defects again. You build no stand-in and plant nothing. Say for each addition which defect of the review it is meant to catch.
4. Say which surviving planted defects still have no case.

## Acceptance

- Every earlier proof of your part still gives its earlier result.
- `cd {worktree}/pilot && {worktree}/.venv/bin/python -m pytest tests -q -k {feature}` passes, and `{worktree}/.venv/bin/python tests/compare_support.py {feature}` ends `mismatches: 0`. Run both again at the end: the other part changes files while you work. Fix what is yours; report the rest with its owner.
- Lint is clean on your files; `import incr.{feature}` loads no `increment` or `pydantic`; the whole pilot suite passes.

## Report, at `{scratch}/reports/fix-<part>.md`

- Per finding: what changed (file and lines), the check, and its result before and after.
- Where today's behaviour differed from the review's description.
- What the note gained.
- Functions that remain the same as today's, by name, and why.
- The three hardest functions: what you changed in each, with lines before and after.
- Anything not fixed, with the reason and what a user loses.
- Behaviour added in this round that no kept test would notice if it broke.
- Line counts before and after, and where the lines went.
