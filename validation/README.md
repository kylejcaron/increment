# validation

The pages of this repository print figures that a simulation measured: a coverage, a share of
false alarms, a power. The studies in `studies/` make them come out again, and `references/`
holds the generators of the reference cases in `tests/references/`.

## Run

```bash
uv run python -m validation              # our numbers beside other tools'; seconds
uv run python -m validation all          # every topic: hours
uv run python -m validation caps looks   # the named studies
uv run python -m validation --list       # every figure and its page; runs nothing
uv run python -m validation caps --runs 300
```

With no name, the command gives the package the reference cases and prints its numbers beside
those the other tools gave, saved in `tests/references/`:

```text
| What we compared            | Other tool   | Theirs    | Ours      | Same |
|-----------------------------|--------------|-----------|-----------|------|
| Difference between two arms | R t.test     | 0.449889  | 0.449889  | yes  |
|   interval, low end         | R t.test     | -0.581518 | -0.581518 | yes  |
|   interval, high end        | R t.test     | 1.481296  | 1.481296  | yes  |
```

`yes` means within 1e-9 in every case, though the table prints six decimals of one case.

With a name, it runs that topic's simulations; `all` runs every topic. A name is the file's name
without `.py`: `caps` runs every study of `studies/caps.py`.

```text
caps: docs/guides/caps.md

| What was measured                   | Docs say | We measured    | Match |
|-------------------------------------|----------|----------------|-------|
| False alarms, cap taken in each arm | 9.8%     | 11.0% ± 0.6    | yes   |
| False alarms, cap fixed beforehand  | 5%       | 4.9% ± 0.4     | yes   |
| Capped estimate of a true +20%      | +17.6%   | +17.26% ± 0.19 | yes   |
| Effect found with the cap           | 42%      | 39.6% ± 0.9    | yes   |
| Effect found without the cap        | 31%      | 29.8% ± 0.8    | yes   |

All 5 numbers match the docs.

"yes" means the number agrees with the docs: within simulation noise, or to the rounding of an exact sum.
"±" is that noise: one standard error.
```

Each table is one page of a topic, printed when the topic is done. A row is a number the page
prints and the study measures. `Docs say` is the page's number, or the number its words stand
for. `We measured` is this run's number in the same unit; `±` is one standard error, and an
exact sum has none. `Match` is:

- `yes`: within five errors plus the page's rounding, at the study's own number of runs. A
  bound gets no rounding.
- `NO`: not within them. The page and the code disagree, or the code changed.
- `not in docs`: the page no longer shows that text.

Progress goes to stderr. Each figure that is not `yes`, and each study that failed, is repeated
under `Needs a look:` with its study.

The command exits 0 when every figure is `yes`, 1 when a figure is `NO` or `not in docs` or a
study failed, and 2 for an unknown name or a `--runs` below 2. With no name, the command exits 1
when a reference number differs, a case fails, or a saved number has no row in `LINES`; `--runs`
with no name exits 2. `--runs` is a quick look: its
`yes` can miss a real change, and an exact sum ignores it. No test measures a figure, so a
study can stop matching its page unseen: run the ones your change touches, and all of them
before a release.

## Add a study

Name the file after its topic; the command finds it without registering. Start from
`studies/percentiles.py`, whose import line is
`from validation._report import Figure, Measured, share, study`; add `average` for a mean.

Return one value for each key of `figures`: `share(hits, runs)` or `average(values)`.
`Figure` also takes `near=` (words of its own line, if the page repeats the number), `also=`
(other pages that print it), `kind="at most"` or `"at least"` for a bound, and `value=` when
the page prints words, with `rounding=` unless it is a bound. `@study(runs=1)` marks an exact
sum. `_report.py` has the rest.

Then run the study at full size, and `make test TESTS=tests/test_validation.py`, which fails
when a page no longer shows a declared figure.

## A figure that moved

`not in docs`: the page's text and the study's declared text differ. Correct whichever one
disagrees with the measurement. Editing only the page gives this.

`NO`: the two agree with each other but not with the measurement. Run the study at the
commit that last changed the figure. If it was `yes` there, the code or the study changed
since, and an intended change updates the page and the study together. If it was `NO`
there too, the page or the study was wrong from the start. Say which in the pull request.

## Reference cases

From the repository's root, regenerate a case with `Rscript validation/references/segments.R`
(R, with `jsonlite`, `metafor` and `exact2x2`) or
`uv run --python 3.12 validation/references/adjustment.py`.
Each overwrites its file in `tests/references/`, which names the tool, its version, the
generator, and each case's inputs, settings (such as `folds`) and expected numbers.
`git diff` should then be empty; if only the tool's version line differs, restore the file; if
numbers differ, find out why before you commit them. A generator never imports `increment`,
and the tests need neither R nor the generators. A new file in `tests/references/` needs a method
in `METHODS` in `validation/_tools.py` that runs the package on its cases, and rows in `LINES`
that show its numbers; without a row, a saved number is reported as unplaced and the bare command
exits 1. The exact conversion test is not in the table: `tests/test_exact.py` holds it to
exact2x2 at a tolerance of its own.
