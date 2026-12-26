# Improvements to make after today's results are matched

The rebuild gives today's numbers first. These changes alter a number, an interval or a verdict, so each is made on its own afterwards, listed on the progress page before it is made, with its evidence. The order is by what a user gains.

| # | What | Why, measured | Where |
|---|---|---|---|
| 1 | A sharper exact test for conversions with small counts, same guarantee | The default for fewer than about 2,140 conversions per arm finds a 10% → 14% effect at 1,000 per arm 69% of the time; standard tests 76 to 78%. False alarms 0.5 to 2% instead of 5%. The width also jumps where the large-sample test takes over | `exact.py`; tracker `f4k5` |
| 2 | Ratios with a noisy denominator: withhold the interval, or use one that holds | Coverage 0.93 to 0.94 at 400 per arm with 30% zeros in the denominator, 0.76 at 60 per arm with half zeros; the row carries a note but looks like any other | `compare.py` |
| 3 | `confidence` on a one-sided exact or clustered row | It says 0.90 where the one end shown holds with 0.95 | `compare.py` |
| 4 | A row whose lift is withheld keeps its arm values and counts | Today they are empty | `compare.py` |
| 5 | Guardrails with `margin_diff` on small conversion counts | The score test passes a bad change 5.4 to 5.8% of the time at a nominal 5% | `compare.py` |
| 6 | Degrees of freedom of a ratio with several covariates | They depend on the unit the numerator is measured in | CUPED unit |
| 7 | Propensity model solved to its optimum | Today stops about 1e-6 short; the guide's first p-value moves by 2e-4 | observational unit |
| 8 | Decisions under an observational design | They can never read `pass`, because arm sizes have no plan to be checked against | `plan.py` |
| 9 | Days: list every calendar day; count a completed window from its last day; one rule for the arms in a primary's level | Each differs between paths or from the guide today | `days.py` |
| 10 | Switchback planning: the coin's second tail; a search that says no when the answer is yes; unusable schedules counted as misses though the schedule tool redraws them | Plans come out too large, or are refused | switchback unit |

Skewed means are not on the list: at 300 against 60 units coverage is 0.92, which the page should say; it is a property of the method, not a fault.
