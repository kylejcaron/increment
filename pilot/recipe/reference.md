# Reference lane: save what today's package does for `{feature}`

Read `{scratch}/briefs/common.md` first. It names the feature, its guide and today's files.

You write a script of public calls on today's package and save its output. That output is the answer key for the rewrite, and later the detector of changes in today's package. You write no new implementation and read no file under `pilot/incr/`.

## You own (create; edit nothing else)

- `pilot/cases/generate/{feature}_old.py`: the script.
- `pilot/cases/{feature}_old.json.xz`: its saved output.
- Throwaway files under `{scratch}/reference/`.

## The script

Recording, comparing and the command line are shared: `pilot/cases/generate/_record.py`. Import them; do not copy them and do not edit that file. Your script defines `CALLS, call = registry()`, its inputs, one function per call under `@call("group.name", "what it exercises")`, and ends with `sys.exit(main(sys.argv[1:], CALLS, __doc__))`. `pilot/cases/generate/switchback_old.py` shows the form in its first 120 lines, including the two lines that make `_record` importable when the script is run from another directory.

- **Commands**, from `_record.main`. `write <path>` records every call. `compare <path>` recomputes and prints one line per difference (`call`, `field`, `saved=…`, `current=…`, tab-separated), then a count line, and exits 1 on any difference. `list` prints each call's id and what it exercises. A path ending in `.xz` is written and read compressed.
- **Public calls only.** Import today's package as a user would: no module or name that starts with an underscore.
- **Calls.** Each call has an id, one line saying what it exercises, and a function without arguments. A call may hold several named sub-results; wrap each in `attempt(...)`, so one that raises is recorded, not fatal. The comparison tests later run this file unedited against the new code, so build inputs in plain functions they can reuse.
- **Inputs** are literal or seeded. No network, no clock, no file outside a temporary directory.
- **Recorded**, by `_record`: everything a call returns, flattened to `path -> leaf` and sorted. Floats as `float:<repr>`, fractions as `fraction:n/d`, decimals and dates with a type prefix. A refusal or error as `$raised.class`, `$raised.code` and `$raised.context.*`. Each coded warning of today's package as (class, code), per call.
- **Not pinned**, by `_record`: prose (`message` and `failure_message` are recorded as present or absent), and the fields that differ between two runs of the same code (`run_id`, `created_at`, `package_version`). Content digests are kept; `compare --ignore-digests` skips them. If you find another field that varies, or a type `_record` records by name only (it says so on stderr), report it; the recorder has one owner. Rendered text and tables belong to the unit that renders; leave them out unless that is this feature.
- **As it is.** Record what today does even where it surprises you: an uncoded error is recorded with its class; a request you expected to be refused records `accepted`. List these.

## What the calls must cover

A **variant** is a design, a route or an option that changes the calculation. Scope is the unit as the common brief draws it.

1. Every example in the guide and reference pages, as written there.
2. Every documented option, for each variant and each metric kind the feature accepts. An option with named values: each value. A numeric option: its default, a typical value, both ends of its allowed range, and a value just outside each end. For each documented threshold, one call on each side. Where another setting divides or masks an option (a level split over several metrics), also a call where it acts alone.
3. Every way a result comes back with a number missing, and every reliability warning or advisory.
4. Refusals, grouped: declarations, columns and domains, values, options the feature does not support, wrong argument types.
5. Each dataframe library the feature accepts (polars, pandas, pyarrow), in and out.
6. **Each public way data comes in.** `docs/reference/capabilities-by-entry-point.md` has a row for each capability and a cell for each entry point. For every cell that concerns this feature: a call that records the result where it says supported, and the refusal where it says refused. Put the same per-unit data through every supported path. Where there is a warehouse path, run it on an in-memory database as the guide's own examples do.
7. Missing data, and numeric edges: no variance, neighbouring integers above 2**53, decimals, large offsets, values near overflow, input rows in another order.
8. **State between calls.** Where the feature registers a plan, keeps a checkpoint or reads back a saved file, one reference call is the whole sequence. Use at least three steps, so a middle step both reads and writes state, and one sequence that runs past its end (a decision reached, then one more step). Record the output of every step and what is carried to the next. Include sequences that must be refused: changed data, wrong order, a stale or edited file.
9. **Randomness.** Where the feature draws or simulates, fix the seed through its public argument and record the draws. Where there is no public seed, record what is stable and list the rest as not guarded.
10. **Combinations with other units.** Where the guide combines this feature with another unit, record one call for each documented combination and list them. The other unit's own options are its own reference's job.

Say how long a whole run takes. The switchback script's 96 calls take about ten seconds.

## Prove it

1. **It reproduces.** `write`, then `compare` in three fresh processes: as is; with another `PYTHONHASHSEED` and `OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1`; from another working directory with `PYTHONPATH={worktree}`. Each must end `0 differences`. A call that cannot be made to repeat is removed and listed.
2. **How much it executes.** Run `write` under statement coverage (`{worktree}/.venv/bin/python -m coverage run --source=increment`, with `COVERAGE_FILE` under `{scratch}/reference/`). Report executed and total statements for each of today's files that belong to the feature. List every unreached region by function, with the reason: reachable only from a route outside the feature; called from nowhere in the package; a guard that an earlier check always pre-empts; or not found. Add calls until what remains has a reason.
3. **It detects changes.** Copy `increment/` to `{scratch}/reference/copies/<id>/increment/`, plant one change per copy, and run `compare` with `PYTHONPATH={scratch}/reference/copies/<id>` from outside the worktree. Check on stderr that the copy was the one imported. The unchanged copy must give 0 differences. Plant at least: a sign in a variance term, a degrees-of-freedom count, a threshold, a refusal code, and one change in every other file of the feature. Keep each change as a diff. For a change that gives 0 differences, add a call that catches it, or show why no public output can change.
4. **Where it is thin.** Name the behaviours that only one call sees, or that show only as wording. For each one an input can reach, add a directed case: one more call, `directed.<name>`. Later lanes append directed cases the same way (common rule 2); there is no separate file of them.

`write` the final output at the pinned commit to `pilot/cases/{feature}_old.json.xz`, check that `compare` on it gives 0 differences, and state the commit in the script's first lines. Leave no uncompressed `.json` under `pilot/cases/`: a kept test reads every `cases/*.json` there as a table of cases.

## Report, at `{scratch}/reports/reference.md`

- Files and line counts; number of calls by group; number of fields, result rows and recorded refusals.
- Each command with its last line; the coverage table; the unreached regions with reasons.
- The planted changes: what, where, differences, which calls caught each, and those that gave none.
- Every field dropped and why; every ruling you made where this brief was open.
- Outcomes recorded as they are that look like defects.
- What the script does not guard, said plainly: executed is not the same as guarded.
