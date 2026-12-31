# validation

The pages of this repository print figures that a simulation measured: a coverage, a share of
false alarms, a power. The studies in `studies/` make them come out again, and `references/`
holds the generators of the reference cases in `tests/references/`.

## Run

```bash
uv run python -m validation caps looks   # the named studies
uv run python -m validation              # all of them: hours
uv run python -m validation --list       # every figure and its page; runs nothing
uv run python -m validation caps --runs 300
```

A name is the file's name without `.py`: `caps` runs every study of `studies/caps.py`.

```text
caps.false_alarms: 3,000 runs
  same         false alarms, cap taken in each arm
               docs/guides/caps.md says 9.8%; measured 11.0% ± 0.6
  same         false alarms, cap fixed beforehand
               docs/guides/caps.md says 5%; measured 4.9% ± 0.4
  took 26 s

caps.accuracy: 3,000 runs
  same         capped estimate of a true +20%
               docs/guides/caps.md says +17.6%; measured +17.26% ± 0.19
  same         effect found with the cap
               docs/guides/caps.md says 42%; measured 39.6% ± 0.9
  same         effect found without the cap
               docs/guides/caps.md says 31%; measured 29.8% ± 0.8
  took 21 s

5 figures: 5 same.
same: within five standard errors at the study's own size, plus the page's rounding.
± is one standard error of the measurement.
```

Each figure has two lines: its verdict and what it is, then what the page says and what the
study measured, in the page's unit. `±` is one standard error of the simulation; an exact sum
has none. Where the page prints words, the number they stand for follows: `says "1,000", read
as at most 0.001`.

- `same`: within five errors plus the page's rounding, at the study's own number of runs. A
  bound gets no rounding.
- `moved`: not within them. The page and the code disagree, or the code changed.
- `not on page`: the page no longer shows that text.

The command exits 0 when every figure is `same`, 1 otherwise, and 2 for an unknown name or a
`--runs` below 2. `--runs` is a quick look: its `same` can miss a real change, and an exact sum
ignores it. No test measures a figure, so a study can stop matching its page unseen: run the
ones your change touches, and all of them before a release.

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

`not on page`: the page's text and the study's declared text differ. Correct whichever one
disagrees with the measurement. Editing only the page gives this.

`moved`: the two agree with each other but not with the measurement. Run the study at the
commit that last changed the figure. If it was `same` there, the code or the study changed
since, and an intended change updates the page and the study together. If it was `moved`
there too, the page or the study was wrong from the start. Say which in the pull request.

## Reference cases

From the repository's root, regenerate a case with `Rscript validation/references/segments.R`
(R, with `jsonlite` and `metafor`) or `uv run --python 3.12 validation/references/adjustment.py`.
Each overwrites its file in `tests/references/`, which names the tool, its version, the
generator, and each case's inputs, settings (such as `folds`) and expected numbers.
`git diff` should then be empty; if only the tool's version line differs, restore the file; if
numbers differ, find out why before you commit them. A generator never imports `increment`,
and the tests need neither R nor the generators.
