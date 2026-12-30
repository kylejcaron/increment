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

A name is the file's name without `.py`. Each line reads: the topic and its study
(`caps.false_alarms`; the command takes only the topic), the page, the claim, the page's text,
the measured value, its simulation error (`-` for an exact sum), the runs, and the verdict. A
percentage is compared with a share: `88%` against `0.8755`.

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
(R, with `jsonlite`, `metafor` and `exact2x2`) or
`uv run --python 3.12 validation/references/adjustment.py`.
Each overwrites its file in `tests/references/`, which names the tool, its version, the
generator, and each case's inputs, settings (such as `folds`) and expected numbers.
`git diff` should then be empty; if only the tool's version line differs, restore the file; if
numbers differ, find out why before you commit them. A generator never imports `increment`,
and the tests need neither R nor the generators.
