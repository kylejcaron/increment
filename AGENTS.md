<!-- BEGIN KATA (managed by `kata init --with-agents`) -->
## kata issue tracker

This project uses [kata](https://github.com/kenn-io/kata) as its shared issue
ledger. Run `kata quickstart` at the start of each session for the full agent
contract. The short version:

- Search before creating: `kata search "<keywords>" --agent`.
- Prefer updating existing issues over duplicates (`kata comment`, `kata label add`, `kata edit`).
- Default to `--agent` for ordinary reads and mutations; use `--json` only when a script needs structured data.
- Close only verified work: `kata close <ref> --done --message "<scope + verification>" --commit <sha>`.
- If work is incomplete, label `needs-review` and comment what remains rather than closing.
- Never `kata delete` or `kata purge` without explicit user authorization.

## kata work.* conventions (agent orchestration)

When working a kata-tracked issue, keep its `work.*` metadata truthful:

- On claim/start: `kata meta set <ref> work.attention ok`; if the work has a
  dedicated branch, stamp it once with `kata meta set <ref> work.branch <branch>`.
- Signal live state: `kata meta set <ref> work.attention stuck|needs-human|ok`
  plus a one-line `work.attention_msg` saying why. Raise `stuck` when you cannot
  proceed, `needs-human` when you want review; clear back to `ok` when unblocked.
- Never stop with the signal stale: close the issue, or leave the attention
  pair reflecting the hand-off.
- Coordinators read `work.*` on issues they delegated; only the working agent
  writes them. `work.*` on closed issues is meaningless.
<!-- END KATA -->

## Terminal orchestration

- In a Rex session, use Rex only; do not invoke Orca CLI, automation, or GUI tools unless the owner explicitly requests Orca. Inherited environment variables and workspace paths are not authorization.
- Reuse existing panes. Do not create windows, tabs, or splits for commands, retries, tests, reviews, or launched processes without an explicit owner request.
- One session owner controls terminal layout; every launched process receives the same restrictions and a launcher guard rejecting Orca and terminal-creation commands.
- If existing exited command panes cannot be reused, use captured tool output rather than creating more panes. Do not close panes, clear scrollback, or send input to an active command without permission.

# Contributor guidelines

Increment turns the data of an experiment into a decision: `incr.analyze(df, ...)`
compares the arms, says what was found and gives a verdict. Everything else sizes
an experiment, checks it, assigns users or shows the result. `docs/api.md` has
every call.

## Where things are

| Path | Holds |
|---|---|
| `increment/` | the package: a core, and one unit per feature |
| `tests/` | its tests; those marked `tooling` test the repository |
| `docs/` | the pages for users; `docs/development/` is for us |
| `docs/development/core.md` | the layers, the shared types, how a unit attaches, the rulings |
| `docs/development/methods/` | one note per unit: its formulas and their derivation |
| `docs/development/engineering-standard.md` | what evidence, range, errors and tests a change needs |
| `docs/development/later.md` | improvements that would change a number |
| `examples/` | notebooks |
| `validation/` | studies that make the simulated figures of the pages come out again, and the generators of `tests/references/`; run on demand |
| `sdks/`, `integration/` | the assignment SDK for JavaScript, and its check against Python |
| `packages/metric-definitions/` | `increment-metrics`, a package with its own version |

## Layers

- A unit is a folder of `increment/` or a file that `increment/_units.py` names;
  every other file is the core. The core never imports a unit. A unit imports the
  core and itself, never another unit.
- `_units.py` maps a user's word to the unit that serves it, and imports it when
  the word is used. A new unit gets its line there and in `tach.toml`.
- `import increment` stays light: no NumPy, no unit. Ibis is imported by the
  warehouse files alone, and a user without the extra is told what to install.
- An estimator is reached from a dataframe, from saved totals and from a
  warehouse with the same numbers. A new way in ends in a `Reading`; it does not
  bring its own arithmetic.
- `make lint` and `tests/test_boundaries.py` check the imports.

## Making a change

- Read the unit's method note before its code, and find the owner first: a rule
  that every metric shares is in the core (`plan.py`, `compare.py`,
  `unit_table.py`), a rule of one feature in its unit.
- **A change of a number, an interval or a verdict** is made on its own. It needs
  a line in `docs/reference/release-history.md` that says who is affected, the
  changed formula in the method note, and a test that fails without it,
  and where a page prints the number from a simulation, its study in
  `validation/studies/`, new or updated. An improvement that waits goes in
  `docs/development/later.md` with what was measured.
- A new method follows rule 5 of the engineering standard and says how it
  combines with covariates, ratios, clusters, segments, looks and caps: it works,
  or it is refused with a route. "What combines" in `docs/api.md` is held to that
  by a test.
- With `sequential=`, a threshold, weight or coefficient must be fixed before the
  users it is applied to arrive, or the method must account for estimating it.
- Public names describe experiments, metrics and decisions. Derive a default
  before adding an option; keep the assumptions visible.
- A refusal goes through `errors.refuse` with a code of `CODES` and a `route`
  that works, before data is read where it can be. One hazard has one code on
  every way in.
- A row that cannot be estimated stays in the result, with its reason. One metric,
  arm or segment never costs the others theirs.
- Every reason, note and finding a user can read is one plain sentence in
  `words.py` or in the unit's `REASONS`.
- Delete before you add. A removed feature goes everywhere at once: code, pages,
  tests, saved values, and a row in `docs/moving.md` if 0.1 had it.
- Name no other A/B-testing package anywhere: no comparison, no credit.

## Tests

- `make test TESTS=tests/test_x.py::test_y` while editing, then the files your
  change touches. `make check` (lint, typecheck, test) before you push. CI runs
  everything on every pull request, slow tests too.
- What to test follows rule 12 of the engineering standard: what a user sees, at
  a tolerance. Not wording, private structure or exact bits.
- A new test is seen to fail first: break the code by one line, or use a second
  worktree at the base. Never `git stash`. Expected values come from a closed
  form, another tool or the note, not from running the code.
- `slow` is for a test over 1 second, or over 5 if it is `integration` too.
  `integration` is for one that opens a warehouse, a process or a browser; the
  fixtures for folders and warehouses give the mark by themselves.
- Tests do not depend on each other or on their order, and use no network. Tests
  that open a warehouse get it from `tests/warehouse_support.py`, so that they
  run on PostgreSQL as well.
- A comparison between two ways in (table, totals, warehouse, planning against
  analysis) is a test, not a promise in a page.

## Pages

- Write for someone who has not read the others: short sentences, outcome first,
  `import increment as incr` in every example.
- Tests run every example of `docs/api.md` and `docs/guides/` and compare what it
  prints. A new public call must be on a page.
- `docs/limitations.md` holds what a method cannot do. Work not done yet goes in
  the issue tracker.
- Comments and docstrings are short and say why; derivations go in the method
  note. `make lint` checks their length.

## Planning a feature

Put a scope table just below the goal of the plan, before architecture or tasks:

| What would an analyst try? | What works today? | What will this plan do? | Why, or how will we check? |
|---|---|---|---|
| the combination of features and data | the page or test that shows it | add, change, keep, defer or leave open | the check, the reason, or the decision needed |

Cover the requested path and the combinations next to it, not every permutation.
A row makes a decision visible; it does not authorize extra work.

## Working with others

- Work in a worktree on a branch, and use absolute paths: a relative one resolves
  against the session's directory, which may be another worktree. Record the
  path, the base commit and the checks in the issue. One writer per file; do not
  overwrite another's uncommitted work.
- `.superpowers/` and other planning folders are ignored by git; never force-add
  them.
- If the pre-push hook passes but git exits 141, push the same head again with
  `--no-verify` and confirm it with `git ls-remote`.
- Avoid stacked pull requests that edit the same files.
- Every pull request gets a human read of the diff. Statistics, numbers and saved
  formats get a review by someone who knows them; security boundaries get a
  security review. How: `CONTRIBUTING.md`, "Review and handoffs".
- Commit messages, code and pages describe the change in terms of the product.
