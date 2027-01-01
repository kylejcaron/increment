# The exact conversion test: the method

Which rows come here is plain §3.3. Code: `exact.py`, planning `exact_power.py`. One test for both scales, with and without a margin.

**Why this order.** 0.1 ordered the tables by the plain difference of the rates, whatever their noise. The worst control rate is then the highest one the data allow, far from the true one, and false alarms are 0.5 to 2% where 5% are allowed.

| | |
|---|---|
| Distance `y(x; e)` of a table from an effect `e` | the score `z` of Miettinen and Nurminen at the rates likeliest under `e`, its skewness `g` taken out by solving `z = y + g(y² - 1)/6`; `g` within ±3 |
| Rates tried under `e` | the line `p = q(1 + e)`, or `q + e`, inside the box of both arms' Clopper-Pearson intervals, each missing the truth with a chance of 5e-10; its two ends, and rates 0.3 standard errors apart between them. A parabola goes through each three in a row, and the highest top is raised by 0.4%. No rate of the box is as high as `e`: 1; none as low: only the 1e-9 |
| `most(order, least, e)` | 1e-9 plus the largest chance, over those rates, of the tables with `y(·; order) >= least`, made whole so that more in treatment or fewer in control never leaves the set |
| p-value of `e`, one side | `most(e, y(x; e), e)`; two-sided twice that of the side the data lie on |
| Lower end at a tail `u` | `a` solves `y(x; a) = z(u)`; the end is the `e` with `most(a, min(z(u), y(x; a)), e) = u`, so that the table itself is always summed, found to 0.002 standard errors and reported that much lower; within 0.004 of the null the side is asked at the null itself |
| Upper end, and "less" | the same with the arms, and so the effect, turned round |
| Finding | the p-value is below the level **and** the interval leaves out the null. If only one says so, the interval's end is moved to the null, or the p-value to the next number above the level. Without a margin the interval on the other scale is then widened to hold 0 too. An end of the other scale stays where the same end of the scale shown leaves out 0. On a one-sided row only the tested end of the scale shown is moved: the far end is a bound of its own, moved to the null only where its own test, at that end's level, does not find; the other scale follows it. So a row that was not selected shows what the two-sided row shows at twice the level |
| No conversion in control | tested on the scale the request names, the lift by default, which has a lower end and no estimate; a selected row tested for a decrease alone has no end. The row shows the scale that was tested |

**What is guaranteed, and how it was checked.** False alarms, and the misses of each scale's own interval, are at most the level at every rate and size; the argument is at the top of `exact.py`. Its three numerical steps were checked by summing over every table, at rates of 0 and 1 too:

| Sum | Configurations | Largest chance over what is allowed |
|---|---|---|
| misses beside 26,230 reported ends, 2/2 to 120/12 and 100/100, tails 0.05 to 5e-7 | 48 | 0.995 |
| the p-value at every cut above 1e-7, margins of -30% to +50% and ±2 and ±10 points | 270 | 0.997 |
| what a row shows: `P(shown p <= c) / c` for cuts from 0.2 to 2.5 times the level | 384 | 0.996 |
| both at real sizes, 200 to 20,000 per arm, rates 0.1 to 70%, tails to 5e-7 | 250 | 0.996 |

**What it does not do**

- *Levels do not nest.* The ranking follows the level, so another `alpha`, also a looser one, can take a finding away: 5.4% of experiments at 60 per arm (30% against 50%) over levels from 0.02 to 0.10, 0.8% at 200. One ranking for all levels costs up to 60 points of power at strict ones. A cure that seems to keep the power is row 27 of `docs/development/later.md`.
- *A selected row is cut again at another level*, so it can be selected and read `inconclusive`, and its p-value can be the raised one. The p-value it was selected by is valid at every cut.
- *Lift and difference are two intervals.* The lift can leave out 0 where the difference holds it, in 0.01% of experiments over 40 random designs, 0.4% in the worst. Those designs were measured before a control without a conversion was put on the lift; at a few sizes that adds a table: at 30 an arm, 0 against 4 is a finding on the lift and none on the difference, and has a chance of up to 21%. The row is decided on the scale it names. The other way round is mended. The request names the scale of a row, never the data: a row that showed the difference where control has no conversion and the lift otherwise held less than its level where control almost never converts, because the misses of the two scales add (`tests/test_exact.py` sums it).
- *No p-value is below 2e-9* two-sided, though at 9,006 against 9,817 of 30,000 the large-sample one is 2,000 times smaller. Levels below 4e-9 are refused.
- *A lower end of -100%* means that treatment has no conversion. For the difference, -100 points are reported only when every unit of control and none of treatment converts.
- *The lift does not mirror* when conversions and the others are exchanged: no ratio does. The difference and the p-value of no effect do.

**A one-sided row** has the test's level at each end and says so in its confidence, 90% at a level of 0.05; its interval is the two-sided row's at twice the level. On the difference it shows both ends, selected or not; on the lift a selected row shows the end it was tested at, at the level it was selected at.

**What requiring both costs.** Over 400 random designs, 0.04 points of power against the interval alone (0.08 with a smaller arm below 30, at most 3.5 in one design) and 0.3 against the p-value alone.

**Power** (`exact_power.py`). Refused for arms above 10^9 units, and where more than 10,000,000 tables lie near an edge (at a rate of 50%, some tens of millions of units per arm). For each count of one arm, the first count of the other from which both rankings reject. The tables near that edge are ranked once, and the largest chance of all of them is found on one grid, 0.1 standard errors apart. In 17 designs it equals the sum over `compare.py`'s own verdicts to five digits: equal and unequal arms, 14 to 9,072, increases and decreases, one side and two. What is left out is at most 1e-5. A size has the power together with the eight after it (fewer next to the largest arms the test takes; asked for by name, the exact test is refused there), and is the first such from where halving crossed the power; where the power wavers, a slightly smaller one can have it too.
