# validation

The pages of this repository print figures that a simulation measured: a coverage, a share of
false alarms, a power. The studies in `studies/` make them come out again, and `references/`
holds the generators of the reference cases in `tests/references/`. Nothing here ships, and no
workflow runs it.

## Run

In a clone, `uv sync` builds the environment. Then:

```bash
uv run python -m validation caps looks   # the named studies
uv run python -m validation              # all of them
uv run python -m validation --list       # every figure and its page; runs nothing
uv run python -m validation caps --runs 300
```

For each figure the command prints what the page shows, what was measured with its simulation
error, and `same` (within five errors and the page's rounding), `moved`, or `not on page` (the
page no longer shows that text). It exits 0 when every figure is `same`, 1 otherwise, and 2 for
a name that is no study. `--runs` gives a quick look at a long study; its `same` is weaker.

## Add a study

A file in `studies/` draws experiments from a known truth, analyzes each with public calls of
`increment`, and returns what it measured. It declares each figure as the page prints it.
`studies/percentiles.py` is a short one to start from.

## A figure that moved

It is not edited away. Find whether the study, the page or the code is wrong, and say which in
the pull request.

## Reference cases

A generator never imports `increment`. Regenerating needs R with `jsonlite` and `metafor`, or
`uv run` for the Python one; the tests need neither. A file in `tests/references/` names the tool,
its version and the generator, and holds a name, inputs and expected numbers for each case.

Nothing runs these files, so run the studies of what you changed, and all of them before a release.
