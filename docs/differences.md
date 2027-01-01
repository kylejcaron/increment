# What gives other answers than 0.1

On the same data 0.2 gives the same numbers as 0.1, except where this page says otherwise. How to rewrite a call is in [Moving from 0.1](moving.md).

Each line is one of three things: a defect of 0.1 that is fixed, a decision, or something that is not carried over, with what to do instead. The largest change is in [conversions with few events](#2-decisions): they are found more often now.

## 1. Defects fixed

The answer of 0.1 is wrong, or wrong in some cases. Mostly it gives no warning.

### Every analysis

| You | 0.1 | 0.2 |
|---|---|---|
| choose a method for one metric in the plan and analyze saved totals | the choice is ignored: p = 0.0260, from a table of the same units 0.0276 | the choice counts, for a table and for totals |
| set a margin on a secondary metric while the whole plan is one-sided | the margin can be tested on the wrong side, and harm reported as a finding | a margin always asks "is it not worse?" |
| look one way at a secondary judged on the difference: its margin is in the metric's units, or control's average is not above zero | the end that decides is held to half the level: p = 0.036 at 0.05, selected, and "inconclusive" | the end has the level of the p-value, so the two agree: a finding, beside a 90% interval |
| set `margin_lift=` on a conversion that nobody in control has | the difference is shown beside the p-value of the lift: 0 against 2 of 50 reads -1.3 to 11.4 points | the lift is shown, which was tested: no estimate, a lower end of the interval; the difference is in full detail |
| have a conversion that nobody in control has | the interval of the difference beside the p-value of another test, and the two disagree: 0 against 9 of 200 reads 2.4 to 8.3 points beside p = 0.095 and "inconclusive" | the lift, shown and tested: no estimate, a lower end of +182%, p = 0.002, `higher`; the difference, 2.0 to 8.4 points, is in full detail |
| read `confidence` on a one-sided row with one end, of few conversions or of clusters | 0.90, though the one end shown holds in 95% | 0.95, as in every other row with one end |
| read a one-sided row of few conversions that was not selected, a guardrail or a test of one side alone | one end | both ends, each of which fails in 5%, at a confidence of 0.90, as with many conversions |
| have a control average at or below zero, with clusters, in an observational design or in a look with the large-sample method | a lift over a negative base, whose sign contradicts the arm averages: from -10 to -5 reads -50% | no lift; the difference is shown and tested, reason `nonpositive_mean`; in a look, a metric with `margin_lift=` gets no verdict there, and one with `margin_diff=` does |
| pass totals of your own of which one is of nobody or lacks its spread | the call is refused | that row gives its reason, `no_values` or `unknown_spread`, as for the same users in a table, and the others stand |
| have a secondary with fewer than two units in an arm | the call is refused | that row gives its reason, counts among the secondaries and is not selected; the others stand |
| have one arm or one metric with too few units, no spread, a rare category, or a percentile that is not above zero | often the whole call is refused, or every arm loses its row; in an observational design a single unit can give an answer | that row gives its reason, the others stand |
| read only some of the metrics of a plan | the group the secondaries are selected in shrinks, so their verdicts change | a call answers for the metrics it names |
| pass decimals as covariates of an observational design | an internal error about a digest | they are numbers |
| adjust a metric by a column it measures itself, such as a ratio by its denominator | accepted: a change of -9.9% reads as -0.17% | refused |
| adjust a conversion with few events by a covariate | the exact test is silently replaced: p = 0.119 becomes 0.024 with pure noise | a note says so; no lift over a control average that is mostly noise |
| adjust with a covariate and a very small arm | intervals too narrow, 88% instead of 95% at 5 against 50 units, without a word | the same interval, with a note |
| read a ratio whose average denominator is within the critical value of zero | an interval that held the truth in 69 of 100 experiments, with a note | no interval, reason `weak_denominator`; such a secondary is not selected |
| adjust a metric that follows exactly from its covariates, such as the same amount in another currency | a finding from rounding: p below 0.05 in 44 of 100 tables without an effect, at a difference near 1e-15 | no answer, reason `zero_variance` |
| measure a number that is one in every unit of an arm, such as revenue per item at a fixed price | tested on what rounding leaves, in 29 of 40 such tables: `better` with p = 5e-300, or "inconclusive" at one price in both arms; no answer in the others | never an answer, from any source: reason `zero_variance`, over clusters `zero_relative_variance` |
| have a real scatter as small as rounding: about a ratio, below a six-millionth of the spread of the amounts; in a mean, values that differ by their last digit alone, such as neighbouring whole numbers above 2^53 | tested, with an error that is partly rounding | no answer, `zero_variance`: from sums the two cannot be told apart. One customer far above all others makes that spread large: with 1,000 users in each arm and one in each who buys a million times the usual amount at exactly the list price, scatter among the others below about 1% can read as none |

### By segment

| You | 0.1 | 0.2 |
|---|---|---|
| adjust for several covariates, or a category, with units left out for gaps, by segment | wrong numbers, once with the wrong sign (+0.07 instead of -0.17) | the numbers of each segment analyzed alone |
| have one segment with a one-unit arm or a covariate that never changes | every segment is refused | that row gives its reason |
| read segment labels from polars, pandas and pyarrow | three spellings of one label | `true` and `false`, whole numbers without `.0`, numbers in order of size |
| use a statistic of your own by segment | rows without numbers | the function is asked for each segment |

### By day

| You | 0.1 | 0.2 |
|---|---|---|
| give exposures with a time of day | each unit's first day silently drops out | the day of exposure counts, whatever the time |
| read the arms' own averages by day at another `alpha` | always 95% intervals | intervals at the call's level |
| declare a Bonferroni correction over segments and read daily rows | the correction is ignored | it applies |
| write dates as numbers such as 20250301, or as seconds | windows silently lose days: 35.74 for 42.12 | refused: parse them to dates |
| have a table that begins after some users entered | nothing is said | a note with the number in each arm |
| have days on which no unit counts | no row for that day | a row that says `no_units`, from the first exposure on |

### Encouragements

| You | 0.1 | 0.2 |
|---|---|---|
| have an outcome that never changes | the relative effect on takers can read 2e-16 with p = 1e-94, "significant" | `zero_variance` |
| have an outcome far from zero (around 1e9) | small relative effects on takers lose digits, or read 0 | they keep them |
| give a primary metric a margin, and state `exclusion=` | it blocks unless the effect on takers is also above zero, though "no worse" was asked: with no effect at all, about 19 times in 20 | the margin is judged on the effect of being encouraged, as a guardrail's is; the effect on takers is shown |
| look one way at an encouragement by segment (`alternative="greater"` with `by=`) | the side is ignored: every row is two-sided, without a word | the side holds, as without `by=` |
| set a margin on a guardrail of an encouragement by segment (`by=`) | refused | the margin holds in each segment, as without `by=` |
| select a one-sided effect on takers over clusters | its bound is shown at twice the level it was tested at | at the level of the test |

### Priors

| You | 0.1 | 0.2 |
|---|---|---|
| give a prior without saying what it is about | it is read as percent on one row and as revenue units on the next | a prior is on the lift, or on what `on=` names |
| use a Student-t prior | replaced by 80 Normal curves: a chance of 77.4% reads 78.6% | one accurate sum |
| ask for the chance of "better" on a metric without a good side | "better" means higher: latency up 15% is a near-certain win | `chance_higher` always, `chance_better` only with `better=` |
| have one row whose posterior does not fit a number | the whole run stops | that row has no posterior, and says why |

### Observational designs

| You | 0.1 | 0.2 |
|---|---|---|
| have arms in which nothing varies | an estimate alone, without a word | no numbers, reason `zero_variance` |
| compare with few clusters | intervals from a Normal curve hold 77 to 80% of the time at 6 clusters, instead of 95% | from Student's t, with one degree of freedom less than clusters: 87 to 90%, and a note below 40 |
| have units with almost no chance of an arm | the message offers a smaller limit, whose intervals hold 64 to 77% of the time | it offers to leave such units out |

### Looks while the experiment runs

| You | 0.1 | 0.2 |
|---|---|---|
| look from the second unit on with the large-sample method | up to 18% false alarms instead of 5% | no verdict before 20 units in each arm, or more at a stricter level: 40 at 0.5%, 80 at 0.05% |
| continue a saved look after changing a cap, or the units it had used | often accepted without a word | refused |
| have units in a segment that the plan does not name | nothing is said, so a misspelled segment stays empty | the note `unplanned_segments` |
| look one way, or at a guardrail with a margin, while the experiment runs (here at `alpha=0.05`; several primaries or treatment arms divide a primary's level, and its confidence rises) | one end at a confidence of 0.95; a guardrail shows the lower end, or the upper one when it reads `worse`, and with the large-sample method such a row is sure of 0.90 only | both ends: at 0.90 with the large-sample method for a primary or a guardrail, at 0.95 with the exact one; a secondary or a corrected segment reads 1 minus the level its interval was cut at, and keeps one end only where it was selected and cut again |

### Sizes and power

| You | 0.1 | 0.2 |
|---|---|---|
| size from a pilot whose covariate served only a second, secondary method | sized as if the covariate decided: 544 units where 1,944 are needed | sized for the test that decides |
| size a plan with looks and the large-sample method | sized on another scale than the looks test: with 10% treated, 80% power is promised and 63 to 76% given; at equal shares up to three times too large | sized on what the looks test |
| size a plan with looks, unequal arms and skewed values | the skewness is not known: under a rule that keeps to `alpha`, plans for 80% power gave 25 to 93% | counted: the plan reads the skewness from past users, or takes `skewness=`, and says when it has neither; 77 simulated plans for 80% power gave 79% or more |
| size a secondary metric | sized at `fdr` divided by the number of secondaries, though no row is judged above `alpha`: 1,244 per arm where 1,579 are needed | sized at the level it is judged at |
| size from a pilot in which half of the users have no value, with `missing="skip"` | counts only users with a value but says users to enroll: 53% power where 80% is promised | `eligible` is read from the pilot, and all users are counted |
| ask for the smallest lift of a conversion at some sizes: 12,000 to 14,000 per arm at a rate of 6%, 80,000 at 1%, 3,000 at 50% | refused, though the power at the same sizes is given | answered wherever a power is; where both answer, the lifts agree to seven digits |
| size a metric with a baseline read from another one: another column, cap, floor, denominator, kind or rule for gaps | sized without a word: 7,591 per arm from a capped `revenue` where 10,504 are needed | refused, with the call that reads the right one; a typed baseline is taken as it is |
| read a baseline for several covariates or a category | the gain is left out, `cuped_rho=0`, so the size is that without covariates | read by the regression that the analysis fits |
| size for an increase of a mean or a ratio | the spread is taken to stay the same, though a lift usually multiplies: 76% power at +10%, 72% at +30% | the spread grows with the lift: 9.5% more users at +10% |
| size a small treatment arm for a large lift | the error is taken at the true average, but falls short together with it: 77% power at nine to one and +30% | the error where the test just rejects |
| size a few units an arm | scored against the Normal: 3 an arm were said to be enough for +30% on a steady metric, and found it 57% of the time | scored at the analysis's Welch t: 4 an arm, which find it 83% |
| give a `Baseline` a covariate that the metric does not have (`rho=`, `absorbed=`) | for a category, sized as if the metric had it: half the users needed | refused |

### From a warehouse

| You | 0.1 | 0.2 |
|---|---|---|
| have an events table whose last day is only half loaded | that day counts as whole, and so do the users whose days end on it | a day is over when later events follow or `observed_through=` names it; other users wait |
| say `observed_through=` a day that the events do not reach | the table's last day is taken, without a word | the day before the last event, and the note `events_end_early` |
| join an events table that shares no user with the experiment | everybody has zero | the same zeros, and the note `no_events` with the number of events in that table |
| have an events table without a row | everybody has zero, with a warning | nobody has a value |
| have events dated in the future | they are read, and make the table look complete | left out, with the note `events_in_future` |
| have users seen before `start` and again after it | they enter at the later time | left out, with the note `exposed_before_start` |
| have rows without a user or a time in the exposure log | left out, without a word | left out, with the note `exposures_torn` and their number |
| have NaN among the amounts, with `missing: skip` or `zero` | the analysis fails | NaN is an empty cell, as in a dataframe |
| read an encouragement before the time to take it up is over | the user counts as not having taken it up | the user is left out |
| leave `aggregation` out for a column, give `start` a time of day, or put `window_days` on a covariate, in a definitions file | rows are counted; the instant is used; it is ignored | refused when the file is read |

### Segments compared with each other

| You | 0.1 | 0.2 |
|---|---|---|
| have one segment with nearly all of the information | the spread between segments can read 0 | right |
| test small segments for a difference | up to 15% false alarms at 5 units per arm, without a word | Welch's test, by each segment's degrees of freedom: about 5% at 5 units per arm with values close to normal |
| shrink segment differences in a metric's own units | dollars and cents give different answers; the "95%" intervals covered 23.5% | the default spread is a share of control's average |
| ask which segments to roll out when no direction is declared | higher is taken as better, so slower segments are recommended | refused until the metric has `better=` |

### Who to target, and the whole site

| You | 0.1 | 0.2 |
|---|---|---|
| check a ranking that says nothing | rounding noise can pass, with p = 0.0006 | `unavailable`, with the reason |
| rank by outcomes near 1e12 | lost digits: p = 0.0043 for 0.0040 | right |
| have clusters with equal predictions | rounding decides which are taken | they are taken together, or not at all |
| get a rule whose ranking holds, for a treatment that harms everybody or costs more than it gains | "target", and the users to treat | `treat_nobody`; the effects on the treated and on the others are shown, each with its interval |
| treat 40% where 70% have the same prediction | everybody is treated | never more than 40%, and the print says how many |
| check a ranking of skewed values with 10% or 90% treated | false alarms of 9 to 17% at 5% | 4 to 7% |
| rank by something the treatment changed, such as visits during the test | confirmed | `unavailable`, with a note |
| ask for the effect on a user whose category nobody in the fit had, or misspell one | the effect on the commonest category, with its narrow interval | refused, with the categories it knows |
| score a table, or check a ranking, with categories the fit never saw | they count as the commonest one, without a word | the same, with a warning, or in the print, that says how many users |
| have a site baseline that is zero but for rounding | a relative gain of 1.5e16 | no share, with a reason |
| set `alpha` in the plan and ask for the effect on the site | always 0.05 | the plan's `alpha` |
| estimate the effect on the site from few users | intervals from a Normal curve, too narrow | from Student's t, as `incr.analyze`; every interval a little wider |
| give a total for the site that is less than what the experiment's users had | nothing is said | the note `site_total_too_small`, with both numbers |

### Overlapping experiments

| You | 0.1 | 0.2 |
|---|---|---|
| compare overlapping experiments with small treated groups | each group's own spread, which is too small by chance in some: false alarms were 0.12 for one pair and 0.50 for a scan of ten experiments, where 0.05 is promised | at least the average spread of the groups; intervals up to a tenth wider |
| ask to launch both of two experiments where one alone is better than both | `criteria_met`: both are better than neither | `block`, `one_alone_better`, when that is shown, whether you asked for the comparison or not; when only the averages say so, a note |
| scan every pair of many experiments | each interaction is listed and counted twice, once from either side | once: four experiments share the 5% over 30 tests, not 36, so intervals are a little narrower |
| read the launch decision of three or more overlapping experiments, or of a `compare=` without `both` | `not_requested` | `not_evaluated`, `incomplete_scope` (no primary's or guardrail's `both` is tested to judge); no `launching both` line |

### Switchbacks

| You | 0.1 | 0.2 |
|---|---|---|
| have a value column named `Cycle` or `STEP` | replaced by a computed number: 0.0 instead of 4.5 | your column is read |
| have a lift of two units whose bounds hang on rounding | rounding decides whether there are bounds | exact sums decide |
| use a pilot of whole numbers near 2^53, or values near 1e15 | its spread is wrong by 2 to 6% | right |

## 2. Decisions

Both answers can be defended; the new one was chosen for the reason given.

### Every analysis

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| leave a metric out of the plan | it becomes a secondary | a metric without `role=` is reported and decides nothing | what decides is said, not guessed |
| read an adjusted row, or one whose average is at or below zero | averages, counts or the difference are empty | they are shown | an empty cell without need hides data |
| have fewer than about 2,100 conversions in an arm | an exact test that wastes power: 3 against 12 of 400 reads p = 0.18 and a lift of -16% to +116,673%; 10% against 14% is found in 70% of experiments of 1,000 per arm | a sharper exact test with the same guarantee: p = 0.019 and +22% to +1,585%; found in 79% | the same power with 10 to 36% fewer users, in eight ordinary experiments; against Fisher's test it is 4 to 7%. **Expect more findings, up to twice as many where conversions are few:** of 118,325 comparisons of real headlines 29,718 are findings in 0.2 and 14,706 in 0.1, and none of those is lost; Fisher's test finds 28,512. False alarms stay below 5%: at most 4.95% on 24 of those pairs ([how this was checked](validation.md)) |
| read such a conversion at another `alpha` | a stricter level always gives a wider interval, and the p-value moves in its last digits | a finding can also be lost at a looser level: 12 against 22 of 60 is one at 0.05 and none at 0.06; `p_value` is the same at every level, or just above `alpha` where the interval alone decides against a finding | the price of the shorter intervals; [small samples](guides/small-samples.md) |
| exchange the arms of such a conversion | another p-value: 0.104 one way and 0.159 the other for 12 and 25 of 200 | the same | there is no first arm |
| set a margin that nothing can exceed: `margin_diff=1` or more on a conversion, `margin_lift=` above 1,000,000 | always "no worse" | refused | a `5` that was meant as 5 points would pass any harm |
| set `margin_diff=` on a conversion with few events | an approximate test, which lets a bad change pass 5.4 to 5.8% of the time at a nominal 5% | the exact test, at most 5% | a guardrail keeps its promise |
| look one way with whole clusters or in an observational design, when the estimate lies the other way | p = 1 | what a comparison of users gives, one half or more | the size of a p-value means the same in every row |
| ask for a level below 1e-100 with few units, or for the exact test of a conversion below a level of 4e-9 or on more than a billion units an arm | sometimes a result | none | no experiment is so strict or so large |
| pass a table that holds one arm | some views answer | refused | every row is a comparison |
| pass numbers as text, `True` as a number, or `days=3.0` | often read as a number | refused, with what to write | a mistake is told where it is made |
| name columns `n`, `ds`, `metric` or the like | refused | accepted | nothing clashes with them |
| have arms that are numbers | refused in some designs | accepted | |
| give one metric two methods | two rows of one metric | a second metric with its own `name=` | one metric, one answer |
| read warnings | Python warnings and codes on rows | `result.notes` | they are kept with the result |
| leave units without a value out with `missing="skip"` | nothing is said | a note with the number in each arm | it changes whom the answer is about |

### Covariates

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| pass a text column as covariate | refused, unless declared a category | a category | the column's type says it |
| have a gap in a covariate and no rule for it | that metric's rows are empty, with a warning | the call is refused, with the rules to choose from | as for a gap in an outcome |
| mark gaps with `covariate_missing="indicator"` | filled with 0 | filled with the average: the same estimate | no digits lost, and a constant covariate works |
| have a gap in one or two of 10,000 users under `covariate_missing="indicator"` | no row | those users get the average, or the most common level of a category, and a note says so | two users say nothing about gaps, and must not cost the metric |
| have a number and a category that are missing for the same users | no row: one follows from the other | works: the gap they share counts once | users without a profile lack both |
| have one user whose covariate outweighs all others, with several covariates | no row, for one of two reasons that do not name the covariate | no row, reason `high_leverage`, and a note that names it | the way out is that value, not fewer covariates |
| mark the gaps of a category | nothing is said | a note with the number in each arm | as for a number |
| adjust a mean close to zero by several covariates | a lift | the difference, reason `unreliable_lift` | as with one covariate |
| adjust a mean at or below zero by several covariates | no row | the difference and its test | one rule for all rows |
| have a covariate on a metric with `days=`, or on the share of users who come back | refused | works | nothing speaks against it |
| pass the arm, or the column of `by=`, as a covariate | adjusts by it, or says nothing | refused | the column has a part of its own |
| pass a covariate that changes within a unit, by day | the daily averages ignore it | refused | it has no one value |

### Decisions

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| have arm sizes that cannot be checked, and nothing else is wrong: no declared shares, another scheme than single draws, units that chose their arm | the verdict is `block` | `not_evaluated`, with the reason; arms of the wrong size still block | nothing speaks against the change; one fact is missing |
| count only the users a trigger picked | their arm sizes are not checked, and the verdict is `block` | those of all users are checked, then those of the picked: both fit, and there is a verdict; only the second fails, and it is `block`, `trigger_mismatch` | no trigger can change who was assigned; who fires it, the treatment can |
| give `allocation=` without `scheme=` | the arm sizes are not checked, and the verdict is `block` | units count as drawn one by one, and the sizes are checked | that is what the shares mean for most users |
| have a split that is off by a little, above all with many arms | often called consistent: 7,898, 8,126, 8,189 and 7,475 users for four equal arms pass, where chi-square gives p = 1.3e-8. Of 7,014 real headline tests from a period with a known fault, 40% are found | a mismatch, p = 4e-6 for that example; 52% of those tests are found, and 12 of 25,471 others are called (chi-square: 70% and 119). The same promise, 1 false alarm in 1,000 however often you look | 0.1 bets evenly on every possible split, and the more arms, the less of the bet lies near the plan |
| have a metric that is worse than the margin you allowed, beyond doubt | `inconclusive`, as if it were unclear | `worse`, tested on that side; a guardrail then blocks with the reason `guardrail_worse` | a known harm is not an open question |
| read what a verdict rests on | reasons without names, one verdict for all arms | the same verdict, with the metrics of each reason and a verdict for each arm | |
| ask only whether a rate is lower, with few conversions | the end of the interval that is not tested reads -100% | it is empty, as in every other row | |
| have a secondary whose own test finds an effect, and which is not selected with the others | no word | reason `not_selected` | |

### By segment and by day

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| have a segment or a day whose average is at or below zero | an empty row | the difference and its test | as without segments |
| read results by segment where whole clusters were assigned | refused | works | a segment's units, by cluster, are compared as all units are |
| have units without a value of the `by=` column | the segment `__null__`, without a word | the same, and a note says who they are | the label explains nothing |
| read cumulative rows of days that are numbers or labels | refused | works | |
| have a 0/1 column with more than one 1 in a unit's days | refused on some paths | "did it ever happen" | one meaning on every path |
| ask for `fdr` over the segments of a daily series | the correction is ignored | refused | it does not hold there |
| have every unit too late for a metric's window | the call is refused | rows with `no_values` | the other metrics stand |

### Encouragements

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| do not state why the encouragement works only through taking it up | refused | the effect of being encouraged and the uptake, with a note | the statement is needed for the effect on takers alone |
| have a ratio metric and state `exclusion=` | refused once the effect on takers is reached | refused before the data are read; leave `exclusion=` out | there is no effect on takers for a ratio |
| read the p-value of uptake, or of the effect on takers | uptake's belongs to the lift; takers have one for the lift and one for the difference | it belongs to the difference | uptake is a difference of shares, and one effect needs one test |
| have an uptake effect just above the threshold | a note up to 1 above it | up to 2 above it | a 95% interval can hold the truth in fewer than 80 of 100 experiments |
| read uptake by segment | a row per metric | one row, over everyone enrolled | it is one fact |

### Priors, percentiles, your own statistic

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| use a Student-t or a mixture with an encouragement or an observational design | refused | works | |
| have fewer than 30 units in an arm beside a prior | nothing | a note | the posterior is too sure there |
| have a conversion tested exactly that is far beyond doubt | the p-value stops at 2e-06 | it stops at 2e-09, or lower with some hundred thousand conversions, and a line says that it is at most that | the test sets aside that chance for rates it does not try |
| compare percentiles whose values many users share | a sentence on the row when its interval is any wider for it | the note `tied_values`, from 5% wider on | |
| compare percentiles | the arms' percentiles are not shown | in `control` and `treatment` | they are what is compared |
| let your own function fail | some errors pass, others are wrapped | one refusal, with the error beside it | |
| return a statistic without an interval | no reason | reason `not_stated` | |

### Observational designs

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| read an adjusted row | the arms' averages are empty | the adjusted averages | the row's effect is between them |
| set a margin on the lift | refused | works | |
| have a metric counted over so many days, in a table by unit and day | refused with adjustment | works | |
| trim an arm down to one unit | runs | refused | |
| read `method="dml"` | the averages are empty | the same, and a note says why | it has no average of either arm |
| ask how strong an unmeasured cause must be | a call for each row, that gives numbers | a table for every conversion, each row also in words | it is read without the formula |
| compare without adjustment | rows like an experiment's | the column `estimand` says `unadjusted` | the warning stays with the table |
| name `adjust=` with `method="unadjusted"` | accepted, and not used | refused | |
| have weights worth few units, or models that learn from few | nothing | a note | |
| adjust for a column whose values are beyond 1e154 | the column is ignored without a word | refused | |
| use `missing="pattern"` with a method that models the outcome | runs in some cases | refused | |

### Looks while the experiment runs

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| have skewed data and arms of unequal size, with the large-sample method | a verdict on all units | a verdict on all of the smaller arm and a part of the larger one, spread evenly over its arrival; the row counts the units compared, and the note `skewed_for_looks` says why | false alarms of 5 to 45% on skewed values, now at most 5% in the simulated cases, and at most 5.5% where the arms lie otherwise than planned, as in a segment; a true change is seen later |
| have an arm whose units all have one value, as when a metric dies | no verdict at any look; with a covariate, an interval from the covariate's spread alone | a verdict, with the other arm's spread in place of the missing one, and the note `no_spread`; where the one value is not 0, only once the other arm's values are nearly symmetric | the worst crash must not be the one that is not told |
| change the share of an arm on the way, as in a staged rollout | the arm sizes are checked on the total, which can fit: with a metric that moves, up to all experiments without an effect are called different | with `exposed=`, or from an exposure log, checked at the end of every day, in looks and finished analyses, with the same chance of a false alarm, 1 in 1,000; a share that was clearly off the plan blocks, and a note says when and what to do; one day's difference is allowed for, as a job may write one arm a day late. Clusters, and the units a trigger picked, are checked on the total | a metric that moves with time looks like an effect |
| set `margin_diff=` with the large-sample method | refused | works, also where control's average is zero or below | a guardrail on a balance had no way |
| have a conversion beside other metrics in a large-sample plan | one method for the whole plan | `method="exact"` on the conversion tests it by its counts | rare events |
| look at an encouragement with a covariate, or at a table by unit and day | refused | works | |
| change a value that an earlier look used | refused, with the unit and what changed | refused, with the first and last of the 1,000 units it is among | a saved look is a thousand times smaller |
| leave out `expected_units` with the large-sample method, also in a definitions file | 5,000 | refused | it decides where the interval is narrowest, and only you know it |
| look before an arm has a unit | rows or a refusal, depending on the arm | rows with `too_few_units` | a daily job must not fail on day one |
| have ids that are whole numbers | ordered by spelling: 11 before 3 | by size | |
| freeze a metric | with `finalized=` and the units | `freeze=["metric"]`: it stays on the units of the look before | |
| change a unit's segment that no row reads | noticed | not noticed | no answer depends on it |

### Sizes and power

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| ask for a size with several arms | the total of control and one arm | the total of the experiment | it is what you recruit |
| give `expected_units` and ask for a size | refused | the size found takes its place, and the plan prints it | |
| size a plan with looks and the exact method | refused | works | |
| plan for an effect in the metric's units | a lift only | `diff=` too | |
| use a table of past users that holds only the control arm, with a covariate | refused | works | |
| plan looks where only part of the users are triggered (`eligible=`) | refused | works | |
| ask for the smallest effect that very small arms can find | a number | refused when no lift is found often enough | |
| size a conversion with few events | the size where a search happens to stop: 223 per arm, though 218 and 221 reach the power too; the power is summed over a part of the counts when there are many | a size that has the power together with the next eight, for the sharper test: 14,767 per arm for +10% on a rate of 10%, not 15,597; the power is the sum over all counts, right to four digits | a few users more never lose the power; where it wavers, a slightly smaller size can have it too |
| size arms of unequal shares | sometimes one user too many: 401 for 400 | the exact number | |
| size a conversion so rare that the exact test has no answer | the size, without a word | the size, and `set_by='counts'` in the plan | that test did not decide |
| give a baseline over clusters to a plan without them, or the reverse | accepted | refused | it would size another test |
| have a pilot of few users or clusters, or one in which a few users hold most of the value | nothing is said | the plan prints what it rests on, and carries the note `small_pilot` with the range of sizes | from 1,000 users of whom 5% buy, one plan in three has less than 70% power |
| have a pilot of fewer than ten users | a size | refused | two rows say nothing of the spread |
| have a pilot whose average is less than a millionth of its spread | a size | refused | no planned arms find a lift of it |
| read a covariate's gain from a small pilot | a column of noise gains, too | the gain that noise would have is taken off | with 5 users, a third of the plans had less than 70% power |
| ask for more than a million million users an arm, or a lift above 1,000,000 | a size | refused; a percentile's size above a billion units can be off by 5 in 200 billion | no experiment is so large |
| ask for a size or power | the smallest effect, a bound on the power and the basis of the plan come with it | call `incr.mde`; the others are gone | saves a search nobody asked for |

### Segments compared with each other

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| have too few segments | no row and no message | a row with `too_few_segments` | |
| ask which segments to roll out | a recommendation whenever the estimates favour it, in 52 to 63% of runs when nothing works | `gains` only with a chance of 95%, else `expected_gain` or `no_gain` | an expected value is no evidence |
| compare only two segments | an average effect with an interval from -20% to +44%, for effects of 10% and 5% | the average without an interval | such an interval says nothing |
| contrast a segment with itself | an answer | refused | |
| contrast segments of a conversion that the exact test decided | refused | works | the error comes from the counts |
| compare segments where whole clusters were assigned | refused | works when no cluster is in two segments, on the difference | |
| state what a change costs in money or minutes | a share of control's average only | `cost_diff=`, beside `cost_lift=` | |
| contrast segments at another `alpha` than the analysis | intervals are rebuilt | analyze with that `alpha` | one place computes intervals |

### Who to target, and the whole site

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| apply a rule that the held-out units did not confirm | it predicts | refused, unless you say `unconfirmed=True` | |
| check a ranking | a Normal approximation; over clusters a bootstrap, or clusters deleted in turn | the arms are drawn again 4,999 times, so `p_value` stops at 0.0002; with 40 shops and a strong ranking 61% of experiments are confirmed, 56% before | right for skewed values, unequal arms and few clusters |
| read the errors of `fit` over clusters | sums over clusters | the same, corrected for how much each cluster draws the fit to itself, with fewer degrees of freedom | false alarms with few shops |
| split units into the half that fits and the half that judges | by an odd or even hash; a seed where a share is chosen | dealt to both halves by arm, in the order of the hash | the halves are equal, and there is no seed to try again with |
| apply a rule over drawn clusters to new users | the share of the clusters in that table | clusters whose mean prediction is above the cut found in the experiment | the same rule as for single users |
| have a held-out group that lacks an interval | treat all alike | `inconclusive`, with the reason | |
| ask for the effect on the site with one unit in an arm, very unequal clusters, or no baseline above zero | refused | a row with its reason | as everywhere |
| have several treatment arms on a site | name one | a row for each | |
| ask for the effect on the site of a plan with looks | answered | refused; use the plan without looks if the experiment ran to an end fixed beforehand | the interval would not hold at every look |
| give the site a warehouse experiment with a trigger | all assigned users count | the triggered ones, as in `incr.analyze` | |

### Switchbacks

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| analyze one unit with a schedule of its own | rows without numbers, or refused | refused: two units, a shared schedule or a coin | it has nothing to vary against |
| ask for the chance that a fixed count gives an unusable schedule | an exact sum | an estimate, good to about half a percentage point | the sum cost more than its digits are worth |
| run an uneven coin with few events in the rarer arm | nothing is said | a note | coverage was 92% with 4 events there |
| read a mean or conversion under paired orders or a fixed count | Student's t | the p-value and interval of the schedules the law could have drawn; where there are too few, no interval | with four stores the t's 95% interval held the truth far less often than it said, most where the order was drawn unevenly |
| read a lift under paired orders or a fixed count | Fieller's bounds on control's average | the difference's bounds over control's level in all windows; under an uneven paired order the point moves too | a lift cannot then disagree with its difference |
| change the log after a schedule was read | it is read again | the schedule keeps what it read | a saved schedule opens anywhere |
| plan a switchback | for an effect in the metric's units | for a `lift=` too, and the plan says how many days it takes | |
| have several rows for one step in a warehouse table with numbered steps, such as one per order | they are added up: its guide documents it, so this is no defect | refused, as from a dataframe: add them up in a view, or give their `time=` | a copied row would move the effect without a word |
| have a conversion in such a table that holds more than 0 and 1, or decimals | every value but 0 counts as a conversion, -3 too | refused, as from a dataframe | |
| have flags in a ratio, or in a metric with a forecast, in a warehouse | read as 0 and 1 | refused, as from a dataframe | |

### Checks, logs, assignment and overlap

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| check the data without a trigger | five empty rows about one | one row, `not_asked` | |
| check arm sizes that are all zero | refused | `unavailable`, reason `not_counted` | a check that runs daily must not fail on day one |
| give `health.by_day` the units of each day | running totals are expected | the new units of each day | an arm without a row keeps its total |
| have users without an arm, or in two arms | one conclusion for both | a row for each | they have different causes |
| have a trigger that never fires in one arm | the counts are described | a warning | |
| expect few units in an arm, in a check that runs daily | the check turns into a warning | only a check made `once=True` does | the daily one holds for few units |
| have users without an outcome, in a check of the data | refused | works | the check does not read outcomes |
| evaluate a policy on fewer than 20 units | refused | a result with a reason and no numbers | |
| evaluate a policy when fewer than 10 units have a reward other than its usual one | numbers | a result without numbers, reason `rare_rewards` | an interval from so few events does not hold |
| have a missing context value in a log | depends on the dataframe library | `None`, everywhere | |
| ask an assignment for a unit | a dictionary | a value with attributes; `.to_dict()` gives the dictionary | |
| compare two overlapping experiments whose group sizes do not fit the plan | not looked at | a launch is blocked | the assignment is in doubt |
| have a unit without an outcome in two overlapping experiments | its whole group is emptied | `missing=` decides | |
| have an overlapping experiment that fails while a guardrail has too few units | `insufficient_evidence` | the launch is blocked | the failure is known |
| scan a list of experiments that may not be complete | intervals are withheld | they are shown; name all you would have looked at | only you know the list |
| simulate two experiments with a seed | sizes drawn one after another | in one draw | shorter; other draws of the same law |
| look at an interaction, with or without a margin on its metric | `benefit` and `difference`; a guardrail's margin tests it as `noninferiority` | `higher` or `lower`, two-sided against 0, never `better` or `no_worse` | a larger effect beside another experiment is no gain by itself; a margin is a loss tolerated on one effect |

### From a warehouse

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| read an experiment whose definitions have `trigger:` | everybody assigned is counted, unless you ask for `population="triggered"` | the users whose trigger fired, each from that moment on, and the note `only_triggered` says how many of how many; take the line out of the file for everybody assigned. Our example `express_checkout` goes from +13.5% (all 4,000) to +19.8% (1,533 of them) | the word means what `trigger=` means in Python, and one call gives one answer |
| fill a gap in a covariate under a trigger | with the average of all triggered units | of the units analyzed | as a dataframe does |
| have dates without a time in the events or the exposures | refused | compared by day, with the note `exposure_day_whole` | many tables hold dates only |
| name an obvious way to secrets, settings or raw files in the SQL of a definitions file (`duckdb_secrets`, `read_text`) | allowed | refused; the SQL can still read whatever its connection may read, so a file from someone you do not trust needs a connection that may read little | |
| have names that differ in capitals only | both are kept | refused | some warehouses take them for one |
| have rows without a user in a table of properties | refused | they match nobody and are left out | |
| cut the data off in the middle of a day, or have a trigger at that very instant | the part of the day counts, and the trigger | whole days count | |
| let the warehouse adjust a metric by regression | an error up to 0.2% different from a dataframe's | the same numbers as from a dataframe | one method |

### The dashboard

| You | 0.1 | 0.2 | Why |
|---|---|---|---|
| have an arm's value by day at or below zero, or without spread | left out | shown | |
| have a row without an estimate | the arms' values are shown | a dash, with the row's reason | |
| cap a metric | the arms' values are those before the cap | after the cap | the effect is of capped values |
| have users who came back within some days | shown on the day they entered | no value on a single day | |
| read one property under one name from two sources | a split for each source | one split | |
| read segments selected with `fdr` | selected within one metric of one view | within all metrics of the column | as in `incr.analyze` |
| show a plan with looks | all looks so far, with days | one look, without days | a saved look stands alone |

## 3. Not carried over

| 0.1 | Do this instead | What you lose |
|---|---|---|
| a cap at a percentile of the same data | take the number from earlier data: `cap=`, `floor=` | an interval that allows for the cap being estimated |
| several segment columns in one call | one call a column; one `incr.summarize` serves several | one table |
| `observation_end=` | drop later rows; give one unit a row on the last complete day | |
| pandas periods as days | `.dt.to_timestamp()` | |
| a cutoff at an instant | whole days | part of the last day |
| a row's test statistic, its set of effects, the slope of a covariate | | details of the fit |
| a rule for gaps per covariate | one `covariate_missing=` for all | a mixture of rules |
| `absorb_factor` | `covariate="store"` | input that has only totals per store and arm |
| `estimands=` | leave `exclusion=` out for the effect of being encouraged alone | |
| `sensitivity_methods` in an observational design | a second call with another `method=` | both rows in one table |
| `seed=` of an observational design | nothing is drawn | |
| one prior for a whole call | `prior=` on each metric | |
| a posterior saved as numbers | `incr.bayes.posterior(...)` on the saved result | |
| `infer_lift`, `infer_ate`, `normal_posterior` on bare numbers | `incr.Summary.from_stats`, then `analyze` | |
| saving a result with a statistic of your own | `result.to_frame()` and your dataframe | one file for both |
| a level, a tested value and a prior for each metric, arm and segment of a plan with looks | roles, `alpha`, `fdr` | setting them one by one |
| `fit_predeclared_adjustment` | subtract the adjustment, pass the column | |
| assigned and triggered units in one look | two calls, two looks | one identity for both |
| a chain of earlier looks | each saved look stands alone; `previous=` | proof of the looks in between |
| a table of looks for every past day | a loop over the days with `previous=` | one table from one call |
| a look at the new units alone | pass every unit at every look | |
| the uptake with its own level in a plan with looks | `incr.conversion` of the uptake column in a plan of its own | uptake selected together with the outcomes |
| `select_exploratory_family` | `role="secondary"` in one call | a selection over several results |
| `power_curve`, `duration_days` | a loop over `incr.power`; `traffic=` and `Plan.days` | a table of power by week |
| clusters that are partly eligible, in a typed baseline | `incr.Baseline.from_data` | planning it from known numbers |
| a baseline from a published mean and variance with their confidence | `incr.Baseline.from_data` on the pilot, or the numbers alone | the allowance for the pilot's own error |
| the bound on power under a declared variance for switchbacks | a shared schedule or a coin | a guarantee that rests on a number nobody can state |
| planning a switchback by simulated studies | `incr.sample_size`, `power`, `mde` with a switchback baseline | the answer with few windows, where the formula promises too much: 0.815 for 0.754 at 20 windows a unit |
| pilots and plans saved to a file | `incr.Baseline` from the data; the call again | |
| Cochran's Q and the pooled mean for a spread of your own | `incr.heterogeneity.test` with `prior_spread=` | the raw numbers |
| the refusal of a lift that takes a conversion rate above 1, between segments | | that check |
| a cap at a percentile, ready-made SQL per metric, and the design inside a definitions file | a number; a fact with that SQL; the design in Python | reading them from the file |
| tables written into the warehouse; SQL of each step | `incr.warehouse.sql(data, spec)`; `data.units()`, written by you | a stored copy |
| published artifacts, evidence files, digests, snapshot ids | `summary.save(path)`, `data.units()`; `result.provenance` | proof that a file was not edited |
| a store of your own, and the decision log | `incr.Store`; `decided=`, `decided_by=` | replaying logged decisions |
| runs and moments saved by 0.1 | analyze the data again | old files are not read |
| four history tables and a certified list for overlapping experiments | one table with a column per experiment | naming the pairs that do not fit; proof that the list is whole |
| sets of three to five experiments beside a scan | one `analyze` per set, `alpha` divided by their number | one family for both |
| counts of pending and not eligible units in each group of an overlap | `assign_all(...)`, `to_frame("groups")` | telling pending from missing |
| a prior of your own for the shares of the arms, in their check | | a start of your own: it is fixed, and finds many small deviations and one arm that is off |
| the batch names of a policy log, and how far an unmeasured cause would move each rate | the log itself; the strength that `incr.observational.sensitivity` gives | numbers that were only shown |
| a registry of logging policies, and two built-in policies | `incr.logged_policy.Table`, or a function | |
| shrinking many covariates of a targeting fit (`ard=True`), scores of your own, saved fits and validations | fewer columns in `vary_by`; `incr.Observational(propensity=, outcome=)`; `to_frame()` | reopening a fit |
| intervals for the shares a targeting rule did not choose | `rule(fraction=<share>)` | |
| an effect that bends along a covariate, in targeting (`knots`) | a column you transformed in `vary_by=`, or a category | |
| clusters that count alike whatever their size, in targeting (`cluster_weight="equal"`) | a table with one row per cluster, its mean as the metric | |
| treating the units of drawn clusters one by one (`deploy_grain="unit"`) | `incr.targeting.fit(...).predict(users)`, and a cut of your own | the check of that cut |
| the bootstrap of a targeting check and its options, the number of folds, the seed of a share's choice, the Qini area | none needed: `incr.targeting.validate` draws the arms again and always gives the same answer | |
| a result for the whole site as JSON | `to_frame(detail="full")` | a file that loads back |
| planning a family of segments under looks | the metric as the only secondary, with `fdr=` divided by the segments | convenience |
| `MetricTrends`, `trend_table` | one group-by on the events | |
| `increment.simulate` | | the generators |
| theme classes of the dashboard | `css=` | checked colours |
| adding a metric, or changing between assigned and triggered users, in the live dashboard | name the metrics without a role; a page for each group of users | doing it in one page |
| functions that draw one section | `print(result)`, `to_frame()`, `incr.dashboard.table(result)` for the effects | the drawing of the other sections |
| the page of overlapping experiments, with sets of three to five of them | `interactions=incr.overlap.scan(..., experiment="<this one>")`, which compares it with each other one; `print(incr.overlap.analyze(...))` for two to five at once | a drawing of three or more at once |
