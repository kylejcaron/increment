# Improvements to make after today's results are matched

The rebuild gives today's numbers first. These changes alter a number, an interval or a verdict, so each is made on its own afterwards, listed on the progress page before it is made, with its evidence. The order is by what a user gains.

**Changed already**, because the answer misled in a default print; each was first shown equal to today's: sizes of monitored experiments (planned on what the looks test); the scale of the spread between segments on a difference; the words of the rollout advice; no large-sample verdict before 20 units per arm when monitoring; no "chance better" for a metric without a good side; a caution on posteriors from few units. `DIFFERENCES.md` lists them with everything else that differs.

| # | What | Why, measured | Where |
|---|---|---|---|
| 1 | A sharper exact test for conversions with small counts, same guarantee | The default for fewer than about 2,140 conversions per arm finds a 10% → 14% effect at 1,000 per arm 69% of the time; standard tests 76 to 78%. False alarms 0.5 to 2% instead of 5%. The width also jumps where the large-sample test takes over | `exact.py`; tracker `f4k5` |
| 2 | Ratios with a noisy denominator: withhold the interval, or use one that holds | Coverage 0.93 to 0.94 at 400 per arm with 30% zeros in the denominator, 0.76 at 60 per arm with half zeros; the row carries a note but looks like any other | `compare.py` |
| 3 | Switchbacks with few units: a randomization test over the drawn schedule | The default interval covers 87% instead of 95% with four units, 59% when the order is drawn at 0.8. The package holds the schedule and its law, so nothing is asked of the user. The only alternative today asks for a variance bound nobody can state honestly; it is retired | switchback unit; tracker `I14`, `mzkt` |
| 4 | `confidence` on a one-sided exact or clustered row | It says 0.90 where the one end shown holds with 0.95 | `compare.py` |
| 5 | A row whose lift is withheld keeps its arm values and counts | Today they are empty | `compare.py` |
| 6 | Guardrails with `margin_diff` on small conversion counts | The score test passes a bad change 5.4 to 5.8% of the time at a nominal 5% | `compare.py` |
| 7 | Degrees of freedom of a ratio with several covariates | They depend on the unit the numerator is measured in | CUPED unit |
| 8 | Propensity model solved to its optimum | Today stops about 1e-6 short; the guide's first p-value moves by 2e-4 | observational unit |
| 9 | Decisions under an observational design, and for paired or fixed-count switchbacks | They can never read `pass`, because arm sizes have no plan to be checked against | `plan.py` |
| 10 | Days: list every calendar day; count a completed window from its last day; one rule for the arms in a primary's level | Each differs between paths or from the guide today | `days.py` |
| 11 | Switchback planning: the coin's second tail; a search that says no when the answer is yes; unusable schedules counted as misses though the schedule tool redraws them | Plans come out too large, or are refused | switchback unit |
| 12 | Sizes of conversions tested exactly | A planned size depends on where the search starts (223 per arm, although 218 and 221 also reach the target); at levels the exact test refuses, the size jumps to 688,692 with no warning | `exact_power.py` |
| 13 | Monitoring with unequal shares and skewed data | The verdict is withheld there now (without that 8 to 15% false alarms instead of 5%), which costs most of the first 5,000 looks at 20/80. Hall's correction of 1992 held in 38 simulated cases with nothing withheld, but nothing proves it at every look | `incr/sequential/`; its report has the simulation |
| 14 | The interval of one arm's own value | It covers 93.6% instead of 95% at about 100 units per arm (4,000 simulated experiments, `/Users/kylejcaron/.local/share/increment-rebuild/core/reports/days.md`). The t quantile closes only a part of the gap; the rest is the logarithm on skewed values. To measure before changing | `days.py` |
| 15 | One-sided intervals from a custom statistic | SciPy gives an infinite end for every one-sided interval, and an infinite bound empties the whole row, as today. The open end should be shown as open | `statistics.py` |
| 16 | Power of a switchback with a coin per window and few windows | The formula promises 0.815 where 2,000 simulated experiments find 0.754 (20 windows a unit, 30% treated); 0.824 against 0.807 at 80 windows; right at 200 | `incr/switchback/planning/` |
| 17 | Percentiles by segment and by day | Refused, as today; nothing in the method stands in the way of one interval per segment | `quantiles.py` |
| 18 | Weighted comparisons after trimming | In 2,000 simulated experiments of 1,000 units with a trimmed tail, the error was 1.4 times the true spread and a 95% interval covered 99.3%; the `aipw` method does not have the problem (`/Users/kylejcaron/.local/share/increment-rebuild/core/reports/observational.md`) | `incr/observational/` |
| 19 | Sizing a guardrail with a margin on the difference | Refused, as today, although the page's own example uses such a margin. Turning it into a margin on the lift would be wrong: 7,147 per arm instead of 3,715 in one case, 150 instead of 198 in another. It needs its own model of the test on the difference | `closed_form.py` |
| 20 | Switchback sizes from a small pilot of paired orders | With a pilot of 5 units a plan says 0.82 where the true power averages 0.69; the pilot's variance is raised only for a coin | `incr/switchback/planning/` |
| 21 | The test for a difference between segments | It treats each segment's error as known: with ten segments of 5 units per arm it finds a difference in 16.5% of experiments where there is none; Welch's statistic gives 4.9% | `incr/heterogeneity/` |
| 22 | The rollout verdict | It follows the expected gain alone: with no effect anywhere it still names a segment in 52 to 61% of experiments (the words now say how unsure it is). A rule that asks for a high chance would end that | `incr/heterogeneity/` |
| 23 | Intervals with a covariate and a small arm | They are too narrow: 87.8% instead of 95% at 5 against 50 units, 92.4% at 10 against 100, where the plain interval covers 94.2 and 94.8%. An error of the HC2 kind mends it; a note says so until then | `incr/cuped/`, `compare.py` |
| 24 | Posteriors from few units | A 95% interval misses 11.5% of the time at 3 units per arm and 8.0% at 5; with t tails 5.9 and 5.5%, and 17 and 8% wider. From 30 units on the gain is half a point at most; a note says so until then | `bayes.py` |
| 25 | Switchback sizes where most windows are zero and the shares uneven | With 90% zeros and 4 of 5 periods treated a plan claims 0.86 to 0.89 where 0.80 is true | `incr/switchback/planning/` |
| 26 | Weighted comparisons (iptw) of a few hundred units | A 95% interval covers 91.8% at 200 units and 93.2% at 1,000 under a moderately strong confounder; right at 5,000 | `incr/observational/` |
| 27 | Does the effect vary at all, with few clusters | The test in `incr.targeting.fit` finds variation in 9% of experiments at 20 shops and 8% at 40 where there is none | `incr/observational/targeting/` |

Skewed means are not on the list: at 300 against 60 units coverage is 0.92, which the page should say; it is a property of the method, not a fault.
