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
Each row is a number that a docs page prints, measured again by this run.

  Page says  Measured                Result       What was measured, and where the page says it
  ---------  ----------------------  -----------  ---------------------------------------------
caps.false_alarms · 3,000 runs · 26 s
  9.8%       11.0% ± 0.6             same         false alarms, cap taken in each arm — docs/guides/caps.md
  5%         4.9% ± 0.4              same         false alarms, cap fixed beforehand — docs/guides/caps.md
caps.accuracy · 3,000 runs · 27 s
  +17.6%     +17.26% ± 0.19          same         capped estimate of a true +20% — docs/guides/caps.md
  42%        39.6% ± 0.9             same         effect found with the cap — docs/guides/caps.md
  31%        29.8% ± 0.8             same         effect found without the cap — docs/guides/caps.md

5 figures: 5 same.
  same         the page is within the simulation's noise of the measurement: 4.9 × the ± shown, plus the page's rounding
  ±            one standard error of the measurement; an exact sum has none
```

Each row is one figure: what the page says, what the study measured in the same unit, the
result, and what the figure is with the page it is on. `±` is one standard error; an exact sum
has none. Where the page prints words, `Page says` is the number they stand for and the last
column quotes the words.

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
