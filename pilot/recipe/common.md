# Rules for every lane of the `{feature}` rewrite

Read this first, then your own brief.

## The feature

Short name: `{feature}`. It is used in file and module names. What it is and where today's package holds it:

{files}

Worktree: `{worktree}`. Work only there.
Scratch: `{scratch}`, outside the worktree. Throwaway scripts and their saved output go in `{scratch}/<your lane>/`, reports in `{scratch}/reports/`, the filled briefs are in `{scratch}/briefs/`.

## What this is

The feature is being written again on the small core `pilot/incr/` so that it gives today's results. Today's package under `increment/` is the answer key: read it, run it, never edit it. The whole procedure is `pilot/RECIPE.md`; you do one lane of it. The worked example is switchback analysis (`pilot/SPEC-switchback.md`, `pilot/switchback-method.md`, `pilot/RESULT-switchback.md`, `pilot/cases/generate/switchback_old.py`, `pilot/tests/switchback_support.py`, `pilot/incr/switchback/`). Look there when a brief leaves a matter of form open. Do not take its public surface as a model: it copied today's keywords and class names, and a unit's surface now follows `pilot/API.md`.

## Running things

- Python: `{worktree}/.venv/bin/python` (numpy, scipy, narwhals, polars, pandas and pyarrow are installed).
- Today's package imports as `increment` from the worktree root, or with `PYTHONPATH={worktree}`.
- New code imports as `incr` from `{worktree}/pilot`: `cd {worktree}/pilot && {worktree}/.venv/bin/python ...`. Use the absolute path of the interpreter; a relative one can print a startup warning.
- Put a `PYTHONPATH` on the command itself (`env PYTHONPATH=... python ...`); an exported one may not survive between commands.
- Set `PYTHONDONTWRITEBYTECODE=1`, so a run leaves no file in the worktree.
- Today's package must be the pinned commit. Before your first run, `git diff --quiet answer-key-2026-12-25 -- increment` must exit 0. If it does not, stop and report. Reading git state like this is allowed; changing it is not.

## Rules

1. **Same behaviour first.** The target is today's results, oddities included. Where today's behaviour looks like a defect, reproduce it and list it. Do not fix it.
2. **The answer key does not move; it only grows.** Never edit `increment/`. In the reference script `pilot/cases/generate/{feature}_old.py`, no saved call is changed or removed, and an expected value is never changed to match new code. A lane whose brief says so may append calls (directed cases, ids `directed.<name>`). Before saving again, `compare` against the saved output must print only lines whose field is `<call>`, one for each new call; then `write` the saved output and `compare` once more for 0 differences.
3. **Run, do not read.** A statement about today's behaviour counts as checked only when you ran today's package on that exact case. Mark everything else "read, not run" or "inferred".
4. **Nothing in scope is dropped to save lines.** Whatever is not carried is listed with what a user loses.
5. **Sizes are measured, not targeted.** Report line counts. Never shorten code, a note or a test to meet a number.
6. **Each core file has one owner.** Files directly under `pilot/incr/` are the core. If you need something the core lacks, or a change to a core file, say exactly what in your report. Tell the coordinator at once if it blocks you. Do not edit the core. A private piece you keep until the core has it is named in your report as shared-to-be; it is never an unnamed copy.
7. **A unit imports only the core and itself.** Nothing under `pilot/incr/` imports `increment`, Pydantic or another unit's folder. Allowed there: numpy, scipy, narwhals, the standard library, the core and the unit's own modules. No new dependency.
8. **Matching today is the first half.** The unit is done only when it has also landed on the main branch beside today's package, its lasting tests run without today's package and it meets the scorecard in `pilot/RECIPE.md`. Today's package is replaced once, at the end, not unit by unit. Do not build anything that only the comparison needs into the new code.

## Hard limits

- Edit only the files your brief names.
- Do not commit, stash, reset or otherwise change git state.
- Do not touch the issue tracker. Do not start other agents.
- Do not run today's package's own test suite or the repository-wide checks.
- Never stop a process by name or pattern (`pkill -f`): other lanes run the same commands. Stop only a process id you started.
- If a rule cannot be met, or you need a file you do not own, stop that part and say so in your report.

## Before you report

From the worktree root, on your own Python files only:

```
{worktree}/.venv/bin/ruff check <your files>
{worktree}/.venv/bin/ruff format <your files>
{worktree}/.venv/bin/python scripts/audit_verbosity.py --gate <your files>   # no comment block over four lines
cd {worktree}/pilot && {worktree}/.venv/bin/python -m pytest -q
```

The last must still pass, apart from tests that wait on another lane. Say which those are and the message they fail with.

## Report

Write the full report to the path your brief names. Then reply with a short summary:

- status: `DONE`, `DONE_WITH_CONCERNS` or `BLOCKED`;
- your files and their line counts;
- each command you ran with the last line of its output;
- what you inferred but did not run;
- anything in today's behaviour that looks like a defect;
- anything you could not do, and why.
