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
Caps: is a result still right when extreme values are cut off?
We made up 300 experiments where we know the true effect, and analyzed each one. Each has 10,000 users per arm, and one in ten buys.

| What we tried                                                         | Right answer | We got       | Full run says           |
|-----------------------------------------------------------------------|--------------|--------------|-------------------------|
| No real effect, cap set beforehand: how often is one reported?        | 5%           | 4.3% ± 1.2   | right                   |
| No real effect, cap taken from each arm: how often is one reported?   | 5%           | 10.0% ± 1.8  | too high: don't do this |
| Real effect of +20%, cap set beforehand: what is reported on average? | +20%         | +16.9% ± 0.6 | a little low            |

Why use a cap: it found the real effect in 38.7% of experiments, against 31.0% without.

The docs still print the right numbers (docs/guides/caps.md).
This was a quick run with fewer experiments, so it can miss a real change. "±" is its noise: about two runs in three land this close to the
long-run number.
```

Each table answers one question, and is printed when its simulations are done. `Right answer` is
what a correct method gives: the level for false alarms, the confidence for an interval, the
true effect. `We got` is this run's number; a study run with fewer runs than its own shows its
standard error after `±`. `Verdict` is our reading of the number at the study's own number of
runs, so where a study of the table has fewer, the column is headed `Full run says`. The verdict
shows only while the run agrees with the page:

- agrees: within five errors plus the page's rounding. A bound gets no rounding.
- `CHANGED, was 9.8%`: it does not. The page and the code disagree, or the code changed.
- `not in docs`: the page no longer shows that text.

Progress goes to stderr. Each figure that does not agree or is not on its page, and each study
that failed, is repeated under `Needs a look:` with its study, the page's number (`Docs say`),
this run's number with one standard error after `±` (an exact sum has none), and `NO` or `not in
docs` under `Match`. That goes for a figure with no row in a table too.

The command exits 0 when every figure agrees, 1 when a figure is `NO` or `not in docs` or a study
failed, and 2 for an unknown name or a `--runs` below 2. With no name, the command exits 1 when a
reference number differs, a case fails, or a saved number has no row in `LINES`; `--runs` with no
name exits 2. `--runs` is a quick look: it can miss a real change, and an exact sum ignores it.
No test measures a figure, so a study can stop matching its page unseen: run the ones your change
touches, and all of them before a release.

## Add a study

Name the file after its topic; the command finds it without registering. Start from
`studies/caps.py`, whose import line is
`from validation._report import Figure, Measured, Section, average, share, study`.

Return one value for each key of `figures`: `share(hits, runs)` or `average(values)`.
`Figure` also takes `near=` (words of its own line, if the page repeats the number), `also=`
(other pages that print it), `kind="at most"` or `"at least"` for a bound, and `value=` when
the page prints words, with `rounding=` unless it is a bound. `@study(runs=1)` marks an exact
sum. `_report.py` has the rest.

Put every study in exactly one `Section` of the module's `SECTIONS`. A figure with `tried=`,
`right=` and `verdict=` is a row of its section's table; a section's `closing` sentence can name
any figure of its studies, as `{found capped}`.

Then run the study at full size, and `make test TESTS=tests/test_validation.py`, which fails
when a page no longer shows a declared figure or a study is in no section.

## A figure that moved

`not in docs`: the page's text and the study's declared text differ. Correct whichever one
disagrees with the measurement. Editing only the page gives this.

`CHANGED`: the two agree with each other but not with the measurement. Run the study at the
commit that last changed the figure. If it agreed there, the code or the study changed
since, and an intended change updates the page and the study together. If it did not
agree there either, the page or the study was wrong from the start. Say which in the pull request.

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
