# How the results were checked

In five ways: against the results of other code on real experiments, against numbers that other tools computed for small cases, against sums over every table that can occur, against simulated experiments with a known answer, and against the same data through another route. This page says what was found, and what nobody has checked.

A check finds faults and supports the cases it tried. It proves nothing about yours. What each method assumes is in [limitations](limitations.md).

## Real experiments

Seven public data sets, analyzed on 27 December 2026 with the code that became 0.2.0a1.

| Data | Size | What it tests |
|---|---|---|
| [Hillstrom](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html), e-mail campaigns | 64,000 customers, 3 arms | several arms, skewed spending, segments |
| Cookie Cats, a mobile game | 90,189 players | retention, medians with ties |
| [Turnout](https://doi.org/10.60600/YU/CGMWNW), letters to voters | 344,084 voters in 180,002 households, 5 arms | whole households assigned |
| LaLonde, job training | an experiment, and two groups that are not one | adjustment where nobody was randomized |
| [ASOS](https://osf.io/64jsb), an online shop | 78 experiments, 24,153 rows of totals | summaries, looks while a test runs |
| [Upworthy](https://osf.io/jd64p), headlines | 32,487 tests | few conversions, many arms, arm sizes |
| [Criteo](https://huggingface.co/datasets/criteo/criteo-uplift), advertising | 13,979,592 users | size, unequal arms, encouragement |

**Against 0.1.** Where both use the same method they give the same numbers: all 147,988 rows, 1.17 million numbers, with a largest relative gap of 3e-10. This is weak evidence, as 0.2 was written to give its numbers. Where the method changed, the numbers change. [What gives other answers](differences.md) lists every case.

**Against SciPy.** Where SciPy has the method, estimates, errors and intervals agree:

| Data | Comparisons | Agree | Largest relative gap |
|---|---|---|---|
| Hillstrom | 192 | 192 | 3e-12 |
| Turnout, differences and lifts over households | 72 | 72 | 4e-13 |
| ASOS | 58,782 | 58,782 | 1e-11 |
| ASOS, looks | 128 | 128 | 1e-6, where our search for an end stops |
| Upworthy, a rate as a mean | 233,503 | 233,476 | 5e-13 |
| Upworthy, arm sizes looked at once | 32,485 | 32,485 | 6e-14 |

The 27 that do not agree are pairs of headlines without a single click: SciPy gives 0, Increment says that nothing varies.

**Between routes.** The same data from pandas, PyArrow, DuckDB tables, DuckDB events and saved totals gave the same 348 results, within 3e-12.

## Conversions: every table that can occur

Below about 2,100 conversions in an arm Increment uses an exact test of its own. No other tool gives its numbers, but the reference cases below hold its p-value of no effect to exact2x2's, on the same side of each level. Its false alarms can be computed instead of simulated: give it every table that can occur, and add up the chance of those it calls a finding.

- For 24 real pairs of headlines, at five rates each, that chance was at most 4.95% at a level of 5%.
- On 118,325 real pairs it has 29,718 findings where Fisher's exact test has 28,512. It gives the same verdict in 117,095.
- 0.1 had 14,706 findings on these pairs. None of them is lost.
- Over six pairs of arm sizes, none above 120 users, and 202 rates from 0.02% to 99.5%, a true null is called a finding in at most 4.98%. A guardrail with a margin, tried on four cases and up to 999 rates, lets a change right at its margin pass in at most 4.93%.
- Over those six pairs of sizes and 202 rates, the 95% interval that a row without a margin shows held the truth in at least 95.0% of experiments.
- Over the four guardrails with a margin and 202 rates, the 90% interval that a guardrail's row shows held the truth in at least 90.1% of experiments.
- Over three pairs of sizes of 12 to 30 users an arm and both sides, the 90% interval that a primary tested one way shows held the truth in at least 90.1% of experiments.

`uv run python -m validation conversions` computes the last four points again.

## Arm sizes: a fault whose dates are known

The authors of the Upworthy archive [report](https://www.nature.com/articles/s41597-024-03600-w) that headlines were assigned wrongly from 25 June 2013 to 10 January 2014.

| Tests started | Tests | Called a mismatch | Chi-square, p below 0.001 |
|---|---|---|---|
| in that period | 7,014 | 3,661 (52%) | 4,893 (70%) |
| outside it | 25,471 | 12 (0.05%) | 119 (0.5%) |

It misses faults that a single look would catch. That is the price for looking every day. `incr.health.arm_sizes(..., once=True)` is the test for a single look.

## Simulated experiments

Where the truth has to be known, experiments are drawn from it: false alarms of looks and segments, coverage of intervals with few users or stores, the power that a plan promises. The results are where you need them, good or bad:

- [small samples](guides/small-samples.md) and clusters
- [segments](guides/segments.md) with skewed values
- [looks](guides/looks.md), and [plans](guides/planning.md) for them
- [switchbacks](guides/switchbacks.md) with few stores
- [not randomized](guides/not-randomized.md), [targeting](guides/targeting.md), [logged policies](guides/logged-policies.md), [priors](guides/priors.md)
- [long-term effects](guides/long-term.md): a surrogate index checked on past experiments, and how often its interval holds
- [track record](guides/track-record.md): the averages, forecasts and totals of a programme of experiments
- a bandit's [groups of units](guides/assignment.md): what they [gain and cost](limitations.md)
- [interleaving](guides/interleaving.md#how-it-was-checked): false winners, users needed beside an A/B test, and which faults of a page or a log are noticed

To get a simulated number again, run `uv run python -m validation <topic>` in a copy of the repository, for example `uv run python -m validation small_samples`. Some topics take hours. For each topic the command prints what was tried, the right answer, what it got and a verdict in words. A verdict that reads `CHANGED` or `not in docs` means that the new number and the page no longer agree within five of the simulation's errors and the page's rounding, or that the page lost the number. `uv run python -m validation --list` names every number it covers, and its page. Some simulated numbers on our pages are not among them. A fast test, which draws nothing, fails when a page no longer shows a number on that list. More in [validation/README.md](https://github.com/kylejcaron/increment/blob/main/validation/README.md).

Adjusting for a number and a category together was simulated with equal arms, an outcome linear in the number and a fixed shift per category, in 4,000 experiments per figure: the 95% intervals of the lift held the true lift in 95.2% (normal noise) and 95.6% (skewed noise) with 50 users per arm, and in 94.9% and 95.1% with 500. Where treatment did nothing, false alarms at a level of 5% came up in 4.3% and 5.0% with 50 users per arm, and in 5.3% and 5.0% with 500, in the same order of noise.

## With every change

The fast tests run on every change to the code. They hold results to SciPy, to formulas written a second time in the test, and to the same data through another route. The code examples in the README, on the API page and in the guides are run, and what they print has to be what the page shows. The warehouse queries run in DuckDB and in a real PostgreSQL. Before a release, the tests that reach each part of the SQL also run on Snowflake and BigQuery, where they have to give what a dataframe or plain Python gives. Other warehouses that Ibis reaches are not tested.

Seven methods are also held to numbers that another tool computed, saved in `tests/references/`. The package gives the same numbers, within 1e-9, and the same picks, for six of them. The exact test of two conversion rates is held less tightly, because the package raises its largest chance by 0.4% and tries only rates the data allow. On every table of 30 against 30 users its p-values fall on the same side of 1%, 5% and 10% as exact2x2's; on the 19 tables where the conversions of both arms add up to 30 and exact2x2's p-value is at least 1e-6, the package's is never below it and at most 1% above it. `uv run python -m validation` prints the numbers of the six beside ours, in one table.

| What is held | Computed by | File |
|---|---|---|
| two arms compared: difference and lift | R's `t.test`, and the lift's formulas in R | `plain.json` |
| the difference, adjusted by one number from before | R's `cov`, `var` and `t.test` | `covariate.json` |
| percentiles and their lift | R's `pbinom` and `quantile`, and the formulas in R | `percentiles.json` |
| how much effects differ between segments | metafor | `segments.json` |
| which secondary metrics are picked | R's `p.adjust` | `selection.json` |
| the difference where nobody was randomized, and its error for two of three methods | DoubleML and statsmodels | `adjustment.json` |
| the exact test of two conversion rates: where its p-value is below 1%, 5% and 10% | exact2x2, a package of R | `conversion_exact.json` |

## What nobody has checked

- **Switchbacks and overlapping experiments on real data.** We found no public set with a drawn schedule, or with two experiments on the same users. They rest on formulas and simulations.
- **Looks as they happen.** No public set has users with their day of entry and final outcomes. For ASOS the arithmetic was checked, not what stopping early would have done.
- **Days.** No public log by user and day. The dates in our tests of windows and retention are made up.
- **A strong covariate from before.** In the public sets the best one takes little off the error, or is not balanced.
- **Priors and shrunken segments.** No other tool computed their numbers. Our tests compute them a second way, by numerical integration, and simulations cover some cases.
- **Parts of adjustment where nobody was randomized.** DoubleML and statsmodels were given each person's chance of choosing the treatment, and used straight-line models of the outcome. They did not check the lifts, how Increment fits the chances and its own outcome model, the default error, or the error of `method="aipw"`.
- **The width of a percentile's interval.** R gave the ranks and the percentiles; the formula for the width is ours, and no case has ties inside an interval.
- **The exact test of two conversion rates beyond 30 against 30.** exact2x2 was checked on every table of 30 against 30 users, with equal arms and the p-value of no effect only. Not unequal arms, where the two rank the tables differently; not a margin; and not the intervals, which exact2x2 builds another way.
- **Coverage everywhere.** Simulations cover the cases they name. No method is certified for all sizes and all shapes of data.
- **The track record beyond a skewed mean.** Its simulations covered a heavily skewed mean only; [the limitations](limitations.md#track-record) list what was not simulated.
- **Interleaving on real logs.** It rests on formulas and simulations. How users read a page is assumed there, so your saving over an A/B test will differ.

## Tell us about a number that is wrong

[Open an issue](https://github.com/kylejcaron/increment/issues/new) with the version, the call, the two numbers and where the other comes from. Totals for each arm are enough. Never send ids, credentials or raw data.
