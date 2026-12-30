# Contributing to increment

Thank you for helping. This page says how to set up, change, test and release the
package. The rules for the code itself are in [AGENTS.md](AGENTS.md), for people
as much as for agents, and in the
[engineering standard](docs/development/engineering-standard.md).

## Submitting changes

Without write access, fork the repository, make a branch in your fork and open a
pull request into `main`. For a new method or a new option, open an issue first:
whether the package takes it on is a decision of the code owners.

GitHub lets a pull request merge once `ci-ok` and `cla` pass; it asks a code owner
for a review, but does not wait for one. A maintainer reads and merges it. It is squashed into one commit, and its title becomes a line of the release
notes. Give it one label:

| Label | For |
|---|---|
| `feature` | something users can do that they could not |
| `bug` | behaviour that was not as documented, wrong numbers among it |
| `documentation` | pages only |
| `internal` | nothing a user would notice |

Add `breaking` when a call, a result, a saved file or a refusal code changes so
that a user has to act, and say in the description what to do. Use
`skip-changelog` to leave a pull request out of the notes.

Before 1.0 names, defaults and numbers may change with any release, as the
[compatibility policy](docs/api.md#compatibility-policy) says. From 1.0 on, a
promised call goes in two steps: a release that warns and names the release that
removes it, then its removal in the next major version.

Report a security problem as [SECURITY.md](SECURITY.md) says, not in an issue.

## License and the CLA

increment is licensed under the [Apache License 2.0](LICENSE).

Before your first pull request can be merged, you must sign the
[Contributor License Agreement](.github/CLA.md). Comment the following on your PR and
the CLA assistant records it:

```
I have read the CLA Document and I hereby sign the CLA
```

You sign once and it covers every future contribution.

**You keep the copyright in your work.** The CLA is a license, not an
assignment -- you may reuse, sell, or relicense your own contributions freely.
What it grants increment is the right to sublicense contributed code, which is
what makes commercial licensing and any future relicensing of the project
possible. Without it, a single unreachable contributor can permanently block
both.

Contributing on behalf of a company whose legal team requires its own
agreement? Email kyle.j.caron@gmail.com before opening a pull request.

## Set up

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). DuckDB, which
most warehouse tests use, has no wheel for Python 3.15 yet, so work on 3.12 to 3.14;
`.python-version` asks for 3.12, and uv takes it by itself.

```bash
make install
```

This makes `.venv` and installs the git hooks, which [prek](https://github.com/j178/prek)
runs. Before a push they run ruff and the quick unit tests. `git push --no-verify` skips
them; CI checks everything again.

Commit `uv.lock` when a dependency changes.

## Commands

| Command | Does |
|---|---|
| `make fmt` | formats, and mends what ruff can mend |
| `make lint` | format, ruff, the import layers, dead code, length of comments |
| `make typecheck` | `ty` |
| `make test` | every test but the slow ones |
| `make test TESTS=tests/test_plan.py` | one file, or one test with `::`, slow or not |
| `make test-slow` | the slow tests alone |
| `make test-postgres INCR_TEST_POSTGRES=<url>` | the warehouse tests on PostgreSQL |
| `make check` | lint, typecheck and test: run it before you push |
| `make examples` | runs every notebook |
| `make docs` | runs every notebook and builds the pages; a dead link is an error |
| `make wheel-smoke` | builds the wheel and uses it outside the checkout |

`PYTEST_ARGS` goes to pytest, and `WORKERS=4` limits the processes.

CI runs all of it on every pull request, without labels or exceptions: the checks,
the tests on each Python, the slow tests, PostgreSQL, the wheel on Linux, macOS and
Windows, the pages with every notebook, and the assignment SDKs. Each night the
whole suite runs in random order with the newest and with the lowest dependencies
that `pyproject.toml` allows; a failure opens an issue. The `cloud` tests on Snowflake
and BigQuery run only when somebody starts them: with a nightly run started by hand, as
before a release, or alone. For a change of the warehouse's SQL, do that before you merge:
`gh workflow run warehouse-backends.yml --ref <your branch>`.

## Tests

There are two groups, the default and `slow`, and three more marks:

| Mark | For a test that | Given by |
|---|---|---|
| `slow` | takes over 1 second, or over 5 if it is `integration` too | you |
| `integration` | opens a warehouse, another process or a browser | the fixtures of `tests/conftest.py`, else you |
| `tooling` | tests the repository: releases, workflows, hooks | you |
| `cloud` | also runs on Snowflake and BigQuery | you |

A test without `integration` that opens a warehouse or a process fails and says so.

- **What to test.** What a user sees: a number at a tolerance, a verdict, a code, a
  saved file that opens. Rule 12 of the engineering standard says how much.
- **Where.** One file for each part of the package. Add to the file of the feature.
- **Expected values** come from a closed form, another tool, or the method note, with
  the source named in the test. Never from running the code. Numbers from a tool the tests
  cannot run are a file in `tests/references/`, written by its generator in `validation/references/`.
- **See it fail.** Break the code by one line, watch the test catch it, and undo it.
  For a fixed bug, run the test on the code before the fix, in a second worktree.
- **Random tables** use a fixed seed. A study of coverage or error rates is a file in
  `validation/studies/`, and the page prints what it measures; at most one small case of it
  stays as a `slow` test.
- **Warehouses.** `tests/warehouse_support.py` gives DuckDB in memory, or a schema
  of its own on PostgreSQL. A test must run on both. Mark one `cloud` if it reaches SQL
  that no `cloud` test reaches yet: those also run on Snowflake and BigQuery, where
  every query costs money. Other warehouses are not tested.

The pages are tested too: `tests/test_api_page.py` runs the examples of the API page
and the guides in order and compares what they print, and
`tests/test_boundaries.py` checks who imports whom.

## A change of a result

Some change moves a number, an interval or a verdict that users have seen. Make it
alone, in its own pull request, with:

1. **The reason, measured.** What was wrong, in which case, and by how much: a closed
   form, another tool, or a study in `validation/studies/`, new or updated.
2. **The method note.** Change the formula in the unit's note in
   [docs/development/methods/](docs/development/methods/). A derivation goes there,
   not in the code.
3. **A test** that fails on the old number.
4. **A line in the [release history](docs/reference/release-history.md)**: who is
   affected, what they saw, what they see now, and whether to read old results again.
5. **The pages** that show the number, or say how it is computed.

An improvement that has to wait goes in
[later.md](docs/development/later.md), with what was measured.

## A new method

Besides an approved issue it needs:

- **A question** that users ask and the package cannot answer yet.
- **A note** in `docs/development/methods/`: what is estimated, under which
  assumptions, the published source, what is refused, and how the intervals hold in
  small samples.
- **Evidence** by rule 5 of the engineering standard. A textbook method matches an
  independent implementation; a construction of our own is experimental until its
  error rate has been simulated and published in
  [validation.md](docs/validation.md).
- **A unit** that attaches as [core.md](docs/development/core.md) says: one line in
  `increment/_units.py`, one in `tach.toml`, no import of another unit.
- **Its combinations.** With covariates, ratios, clusters, segments, looks and caps
  it works or is refused, and the table "What combines" on the API page says which.
- **A guide** with an example that runs, and the limits in
  [limitations.md](docs/limitations.md).

If a result of the package disagrees with another tool, open an issue with the
version, the call, both numbers and totals per arm that show it. Never attach rows
about people.

## Pages and comments

Guides are for users who know their experiment and not our words: what to call,
what it prints, what that means, when not to use it. `docs/api.md` is the
reference. Notebooks in `examples/` are run by CI.

A comment says why, in four lines or fewer. A docstring of a public call says what a
caller needs. History and derivations belong in git and in the method notes.

## Releases

The tag is the version. `bump` works it out, checks the commit and makes the tag;
`release.yml` builds, tests and publishes.

1. CI is green on the commit, and so is a nightly run started by hand. `bump` does not
   take the scheduled run, which leaves out the tests on Snowflake and BigQuery:

   ```bash
   gh workflow run nightly.yml --ref main
   ```

   An outage of Snowflake or BigQuery makes that run red too, and `bump` names the job.
   Once it is over, `gh run rerun <run id> --failed` runs that job alone.

2. The validation studies: run `uv run python -m validation` (it takes hours) and read every
   `moved` and `not on page` line. Each is fixed or explained before the tag.
3. Preview, and read the version in the summary of the run. The first release of 0.2
   needs `bump=minor`; for the ones after it, leave that out or see the table:

   ```bash
   gh workflow run bump.yml --ref main -f bump=minor -f dry_run=true
   ```

4. Run it again without `dry_run`, with the same `bump`. This tags the commit and starts `release.yml`.
5. `release.yml` builds the wheel and the source file, checks that both hold the
   package, uses the installed wheel without and with extras, and builds the pages.
   Then it waits for approval of the `pypi` environment. Read the summary of the run,
   which has the SHA-256 of both files, before you approve: this publishes to PyPI,
   and it cannot be undone.
6. It installs the version from PyPI and tries it. A failure here comes after
   publication and takes nothing back.

| From | `bump` | `stage` | To |
|---|---|---|---|
| `0.1.0aN` | `minor` | `keep-current` | `0.2.0a1` |
| `0.2.0a1` | `auto` | `keep-current` | `0.2.0a2` |
| `0.2.0a1` | `auto` | `beta` | `0.2.0b1` |
| `0.2.0a1` | `auto` | `stable` | `0.2.0` |
| `0.2.0a1` | `minor` | `keep-current` | `0.3.0a1` |

`version=` gives an exact version instead, as for a fix of an older line. A tagged
version stays taken, even when publishing failed. `force=true` skips the check of CI
for a prerelease; a stable version refuses it. To work out a version without GitHub:

```bash
uv run python scripts/next_version.py --bump auto --stage keep-current
```

If the start of `release.yml` failed, start it on the tag that exists:
`gh workflow run release.yml --ref v0.2.0a1`.

A stable version promises stable calls, not that every method is certified. Its notes
say what was validated and what was not, from [validation.md](docs/validation.md).

**A fix of 0.1** comes from the branch `release/0.1`, which holds the package that 0.2 replaced.
Make it at the last commit of `main` before the switch, and tag 0.1.0a7 there before the merge.
Start `ci.yml` and `nightly.yml` with `--ref release/0.1`, then `bump.yml` with the same `--ref`.
On `main` a number below 0.2 is refused: `increment<0.2` would install the new package.

**The website.** After publication `release.yml` tells
[getincrement.io](https://getincrement.io/), which opens a pull request with the new
pages; merging it puts them online. This needs the variables `DOCS_SYNC_ENABLED` and
`DOCS_APP_ID` and the secret `DOCS_APP_PRIVATE_KEY`. If the notice was missed, start it
from the website:

```bash
gh workflow run sync-release-docs.yml --repo kylejcaron/getincrement.io \
  --ref main -f tag=v1.2.3 -f sha="$(git rev-parse 'v1.2.3^{commit}')"
```

**`increment-metrics`** has its own version in
`packages/metric-definitions/pyproject.toml`. Run the check of its users on the
candidate, write the digest of the wheel into
`packages/metric-definitions/conformance/versions.json`, and push a tag such as
`v-increment-metrics-0.1.0a1`. That starts `release-increment-metrics.yml`, which asks
for the same approval.

## Review and handoffs

Every pull request is read by a person before it merges. The questions:

- Does it do what the title says, and nothing else?
- Is there now a second way to do the same thing, or code that nothing uses?
- Which users get another number, and does the release history say so?
- Is the evidence the kind that rule 5 asks for, or one friendly example?
- Can someone who made a mistake with it tell from the message what to do?

A change of statistics or numbers is also read by someone who can check the
derivation. Automated review does not replace either.

With Roborev, freeze the head and review the whole range:

```bash
roborev review --quiet --repo <absolute-worktree> --branch=<branch> --base <base-sha> --panel branch_review --wait
```

Write `--branch=<branch>` with `=`: a separate word is read as a commit. `--quiet`
leaves the shared git hooks alone. Check with `roborev show --job <id>` that the job
names the panel, the base and the head you meant, and read the members that do not
vote. Close a finding with a fix or with evidence; a later clean review does not close
it. Do not change the shared hooks or automatic reviews without the owner's word.

When you hand work over, name the commits, the files not committed, the commands you
ran and what they showed, what is undecided, and the next step. Say which of these it
is: written, tested, merged, closed. Stop the old writer before the new one starts.
