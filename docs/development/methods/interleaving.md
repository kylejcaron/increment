# Interleaved experiments: the method

`incr.Interleaved` reads an experiment in which every user saw two rankers' items in one merged list. Code: `increment/interleaving.py`, which builds on `joint_row` of `compare.py`; [sizing](#sizing) builds on `closed_form.py` and `pilot.py`.

**Notation.** For each of `n` users, `t_i` and `c_i` are the user's values for the other ranker and for control. `t̄`, `c̄` are their means, `d_i = t_i - c_i`, `D = t̄ - c̄`. `s_d²`, `s_c²` are the sample variances (divisor `n - 1`) of `d` and `c`, and `s_dc` their sample covariance. The variances of the two estimates and their covariance are `V_D = s_d²/n`, `V_c = s_c²/n`, `C = s_dc/n`. `q` is the `1 - α/2` quantile of Student's t with `n - 1` degrees of freedom (`1 - α` for one side).

## The comparison

One row per metric, of the other ranker against control.

| Number | Formula |
|---|---|
| difference | `D`, interval `D ± q √V_D`: the paired t test |
| lift | `D / c̄`, with the set of lifts `ℓ` not ruled out: `(D - ℓ c̄)² ≤ q² (V_D - 2ℓC + ℓ² V_c)` (Fieller) |
| p-value of no effect | that of `D / √V_D` against Student's t on `n - 1`: the paired t's |

The lift needs `c̄ > 0`; otherwise the row shows the difference (`nonpositive_mean`). When `c̄² ≤ q² V_c`, the set is not one interval with two ends. The lift stays, its ends are empty (`disconnected_interval`), and the row is tested on the difference, with the paired t's interval, p-value and finding. So the finding does not hang on which ranker is control. A set of lifts alone would read `inconclusive` there however small the p-value.

The p-value is the paired t's on every row, for two sides and for one (`alternative=`). Fieller's own one-sided p-value is the larger of that and `P(T > c̄/√V_c)`. Where the lift has two ends the second is below the level, so the row's finding is the same; but a selection reads p-values at stricter levels, where it would depend on which ranker is control.

**One exception.** When all users differ by the same amount, `V_D = 0`, there is no error to test against. With `c̄ > 0` the row has the lift and the difference and no interval, p-value or finding, with the reason `zero_relative_variance`. With `c̄ = 0` it has the difference only and reads `nonpositive_mean`. A paired t would give `p = 0` for a nonzero difference. `V_c` and `C` are set to 0 too, so that the lift does not carry an error from control alone.

**A lift without an error.** It is tested on the difference in the same way. When one ranker's values are the same multiple of the other's for every user, 0 included, the lift is exact and has no ends, while the difference has an error unless all users differ alike. The row then has the paired t's interval and p-value, and keeps the reason `zero_relative_variance` for the lift. So a ranker that earned nothing is found `worse`.

With `n < 2` the row reads `too_few_units`.

## Credit

`incr.interleaving.credit` builds the table from logs. `shown` has one row per item shown (`unit`, `request`, `item`, `position`, `ranker`, `pair`, as `merged.rows()` logs them, with the user's id), and each table of events has `unit` and `item`, with `request` if it names its lists, and with `time` if any table does not. Every count is whole.

1. **Lists.** A list is the rows of one unit and request, so a request id need be unique for its user only. Rows equal in every column used count once. A list whose rows disagree (one item with two rankers, pairs or positions, or two items in one position) is left out whole and counted in `lists_left_out`: find the fault in the log first.
2. **First picks.** In each pair, the ranker of the item with the lower position, summed over every kept list, clicked or not: the lists whose events are credited are the lists whose merge is checked. A pair of which one item was logged counts for that item's ranker, as a page that ends cuts off the later one.
3. **An event that names its list** is matched to the shown row with the same unit, request and item, and its ranker gets one credit. A row with no ranker counts as `nobody`; no match, or no request, as `no_list`. The same event logged twice counts twice.
4. **An event without a request** (an order) follows the same user's last event on that item at or before its time, in any table that names its lists, whether or not that event names a shown list. If it names none, the order is `no_list`. With no such event, or two of different lists at the same time, it is `no_click`: no order of text decides, which a warehouse would sort by its own collation. With `within=`, an order more than that long after the event is `too_late`, taken out before the next rule; one at the limit is credited. An event has at most one order of each table: the earliest of those that follow it; the others are `no_click`. An order placed after two clicks on the item follows the later one, so the earlier click has none. Orders equal in unit, item and time are not merged: one is credited and the others are `no_click`. Each credited order is counted in `delays` as within an hour, a day or a week of its click, or later.
5. **The table** has both rankers' rows for every user with a competing pair in a kept list: the unit column, `ranker` and one column per table of events. It is sorted by unit, then ranker, after it is collected.

**Never by item alone.** Without a click, nothing ties an order to one list: the item may have been in many lists, by either ranker, or bought without looking at any.

**No default limit.** Published limits run from an hour to 90 days, so none suits every product. Each errs in its own way: without one, orders that come anyway follow the ranker with more clicks; with one, the ranker whose items take longer to buy loses orders it earned. `validation/studies/interleaving.py` measures both for the guide. Without `within=` every order with a click behind it is credited, and `delays` shows how long the clicks were before.

**Another rule** goes in `_by_list` and `_by_click`, the two functions that match an event to a list. Nothing after them knows how an event was matched.

Held to a table worked by hand in `tests/test_interleaving_credit.py`.

## The table

- **Absent rows.** A user with a row for one ranker only has 0 for the other, before any `cap=` or `floor=`, so an absent row and a written 0 are the same. A user with no row is not counted.
- **Yes or no** is compared by the same arithmetic on 0/1 values, so interval, p-value and verdict are one test's. This is the large-sample sign test. With few users whose two values differ it is too sure of itself, so a note `approximate_t` goes on the metric when fewer than 20 differ (unless `V_D = 0`, where nothing is tested), and on the result below 20 users. An exact test with an interval of its own is row 31 of `docs/development/later.md`.
- **Whole numbers only.** A mean with a value that is not a whole number, as given and before any `cap=`, has no numbers (`not_a_count`). A count is bounded in practice; an amount often has a few very large values, with which this test can raise too many false alarms. The check stops amounts with decimals, not amounts in whole cents.

## The check and the verdict

`first_picks` counts, for each ranker, the competing pairs in which its item was placed first. The two counts are tested at one half by the arm-size check of [`srm_health.md`](srm_health.md) §2.1 (independent draws, always valid: a fair merge is flagged at most 1 time in 1,000). An alarm blocks with `allocation_mismatch`. Without `first_picks` the arms are not counted and the rows are the same, but no verdict can be `pass`: `allocation_not_checked` is named, and a primary that is inconclusive or worse still blocks.

## What the tests hold it to

`tests/test_interleaving.py`: against SciPy's `ttest_rel`, for a two-sided count the difference, its standard error, interval and p-value, and for a yes or no and for one side the p-value; each end of the lift's set against the closed form, where `(t̄ - (1 + ℓ) c̄) / √(V_t - 2(1 + ℓ) V_tc + (1 + ℓ)² V_c)` equals `±q` (`V_t`, `V_tc`, `V_c` the variances and covariance of the two means).

## Sizing

`incr.sample_size`, `incr.power` and `incr.mde` size the design from a pilot: the table that `analyze` reads, of `m` users and the two rankers to be tested, read by the same code. Notation as above, with the pilot's `t̄`, `c̄`, sample variances `V_t`, `V_c` and covariance `C` of the users' two values. A planned lift `L` of control's average is the difference `D = L c̄`.

**Variance of a user's difference.**

- A count: `V(L) = g² V_t + V_c - 2 g C` with `g = (1 + L) c̄ / t̄`, which takes the pilot's own lift out and puts the planned one in. For `g < 1` the other ranker's part is `g² V_t + g (1 - g) t̄`, in `V(L)` and in `V(0)`: taking a lift out of counts removes clicks one by one, each kept with chance `g`, and does not shrink each user's count, so the chance of each click adds noise of its own. Without the term a pilot that had a winner plans too few users. An increase multiplies every value and a decrease keeps the spread: `V = max(V(L), V(0))`.
- A yes or no: `V = min(1, q + |D - (t̄ - c̄)|) - D²`, with `q` the share of the pilot's users whose two answers differ. At least that share must change an answer to move the difference, and each adds at most one user who differs. A rate above 1 is refused.

`V` is then raised to its 80% upper bound on `m - 1` degrees of freedom, as a mean's variance is in [`planning.md`](planning.md), for a yes or no too, as more than its rate is read.

**Power** is that of the paired t test on `n` users: the noncentral t on `n - 1` with noncentrality `D √n / √V`. Its p-value is the readout's. The size is the first `n` from 2 with the power; the smallest effect the first lift from 0, upwards unless the test looks down, up to the largest lift planned (a rate of 1 for a yes or no). For a count the noise can outgrow the lift, so that the farthest lift has less power than a nearer one: lifts are tried outwards in steps of a tenth, and the first with the power is narrowed down to the smallest. The level is the one the metric gets in its spec.

**What is conservative.** An increase is planned as multiplying each user's count, which is more noise than clicks added one by one, and a yes or no takes a bound on the users who differ. So a large planned lift and a yes or no get more users than needed: in simulations planned for 80% power, a count had 85% at a lift of 20%, and "any click" 90% at 8%. A yes or no's pilot lift is allowed for by that bound, not taken out.

**The note `small_pilot`** takes the pilot's degrees of freedom from the pilot's rule in `planning.md`, with control's average, `c_i - c̄` for what a user adds to it, and the centred differences with their skewness.

**Which pilot.** Planned over needed users, 8 simulated cases of the [world](#simulations) below, a pilot of 40,000 users or more:

| Pilot | Planned / needed |
|---|---|
| the two rankers themselves | 1.00 |
| two equal rankers that disagree as much | 1.00 to 1.02 |
| rankers that disagree more than those tested | 0.44 to 0.84: too few |
| the setup check (one ranker, lists shuffled) | 0.70 to 3.6, by how much was shuffled: not a pilot |
| no pilot: past clicks through a merge nobody saw, then `31 / (k L²)` | 1.34 to 1.69 |

`k` is the clicks per user on items that belong to one of the two rankers. The size needed goes as one over it, and scaled by it every pilot above is within 0.91 to 1.13. The last row is `(1.96 + 0.84)² V / D²` with `D = L k / 2` and `V = k`, which is `31.4 / (k L²)`.

**Tests.** `tests/test_interleaving_sizing.py`: the power against SciPy's `nct`, the size as the first with the power, the two searches as inverses, the yes or no variance by hand, a nearer lift where the farthest fails, the refusals, and simulated checks of the planned power, from a pilot of equal rankers and from one that had a winner.

## Simulations

[The script](https://github.com/kylejcaron/increment/blob/59dda059f2f35ba5efbc620538f6a8e43e22e7be/scripts/simulate_interleaving.py), seed 2026, 2,000 experiments a cell, drawn from 200,000 users a world. The bars, set beforehand for 100 users and more: at most 7.5% false winners with equal rankers, at least 92.5% coverage of the lift, at most 0.5% of fair merges blocked. Every interleaved cell met them; at most 0.1% of fair merges were blocked.

**The world.** A user has a preference for each of 8 topics (normal, sd 0.7), a factor for how readily they click (log-normal, sigma 0.8) and a number of visits (log-normal, median 2, sigma 1, at most 50). A visit has 40 items with a topic and a quality (normal, sd 1); utility is preference plus quality. A ranker orders by utility plus an error both share (sd `c`) plus one of its own (`s`; `s_n` is the new ranker's). A click has the chance `factor · expit(utility - 2)`, at most 1, on a place the user looks at: *by place*, place `p` with chance `p^-0.7`; *top down*, going on with chance 0.9, or 0.5 after a click.

| World | `c`, `s`, `s_n` | Shared of the top 10 | Lift in the list / of a rollout, by place | Top down |
|---|---|---|---|---|
| equal | 0, 1, 1 | 5.2 | -0.1% / +0.0% | +0.1% / +0.1% |
| slightly better | 0, 1, 0.913 | 5.4 | +3.4% / +2.1% | +4.1% / +1.2% |
| clearly better | 0, 1, 0.747 | 5.6 | +10.8% / +6.1% | +12.6% / +3.2% |
| same mistakes | 1, 1, 0.85 | 6.2 | +4.4% / +2.1% | +5.1% / +1.1% |
| almost the same | 1, 0.272, 0.05 | 9.0 | +6.8% / +0.8% | +7.5% / +0.3% |

The true lifts are those of the 200,000 users. `s_n` was set from the rollout's lift alone, before any interleaved result was read.

**Names a winner / holds the true lift**, in % of experiments, by number of users. With equal rankers the first is the share of false winners, elsewhere the power: the worse ranker won in at most 0.6%.

| Metric | World | Clicks | 100 | 300 | 1,000 | 3,000 | 10,000 |
|---|---|---|---|---|---|---|---|
| clicks | equal | by place | 4.5 / 95.7 | 5.9 / 94.2 | 5.2 / 94.8 | 4.7 / 95.3 | 5.0 / 95.2 |
| clicks | equal | top down | 3.7 / 96.2 | 5.3 / 94.6 | 5.1 / 94.9 | 4.8 / 95.6 | 5.3 / 94.8 |
| clicks | slightly better | by place | 7.3 / 95.5 | 13.8 / 95.0 | 32.6 / 94.9 | 76.4 / 94.2 | 100.0 / 95.2 |
| clicks | slightly better | top down | 7.6 / 95.2 | 14.8 / 95.0 | 38.1 / 95.0 | 79.1 / 94.7 | 99.9 / 95.3 |
| clicks | clearly better | by place | 29.5 / 94.8 | 72.7 / 95.3 | 99.5 / 94.7 | 100.0 / 94.7 | 100.0 / 94.0 |
| clicks | clearly better | top down | 30.3 / 95.2 | 75.1 / 95.5 | 99.8 / 95.0 | 100.0 / 94.6 | 100.0 / 94.4 |
| clicks | same mistakes | by place | 7.5 / 95.4 | 16.4 / 95.2 | 42.2 / 95.8 | 86.6 / 95.7 | 100.0 / 95.2 |
| clicks | same mistakes | top down | 8.4 / 95.3 | 17.1 / 95.0 | 46.1 / 95.2 | 89.4 / 94.4 | 100.0 / 94.2 |
| clicks | almost the same | by place | 9.4 / 96.0 | 19.1 / 94.6 | 52.9 / 95.1 | 94.5 / 95.9 | 100.0 / 95.4 |
| clicks | almost the same | top down | 7.9 / 96.0 | 19.0 / 95.7 | 47.4 / 94.5 | 92.2 / 95.0 | 100.0 / 94.9 |
| any click | equal | by place | 6.6 / 93.4 | 5.5 / 94.6 | 4.9 / 95.0 | 4.7 / 95.3 | 4.8 / 95.3 |
| any click | equal | top down | 5.5 / 94.8 | 4.7 / 95.3 | 4.2 / 95.8 | 5.5 / 94.5 | 4.9 / 95.2 |
| any click | slightly better | by place | 5.3 / 95.0 | 5.9 / 95.0 | 10.7 / 95.3 | 20.2 / 94.5 | 53.8 / 95.0 |
| any click | slightly better | top down | 5.1 / 95.8 | 5.5 / 95.7 | 9.0 / 95.5 | 20.1 / 94.7 | 52.1 / 94.9 |
| any click | clearly better | by place | 9.7 / 94.9 | 17.3 / 95.2 | 48.5 / 95.7 | 90.8 / 95.8 | 100.0 / 94.8 |
| any click | clearly better | top down | 10.2 / 95.3 | 20.2 / 95.0 | 51.7 / 94.1 | 92.5 / 95.2 | 100.0 / 95.3 |
| any click | same mistakes | by place | 5.8 / 95.1 | 7.3 / 94.2 | 11.8 / 94.5 | 24.2 / 94.7 | 61.8 / 94.9 |
| any click | same mistakes | top down | 5.6 / 95.1 | 6.5 / 95.0 | 11.2 / 94.1 | 24.2 / 94.2 | 56.9 / 94.7 |
| any click | almost the same | by place | 7.0 / 94.7 | 10.2 / 95.3 | 21.7 / 95.1 | 52.6 / 95.2 | 94.8 / 94.4 |
| any click | almost the same | top down | 6.2 / 95.2 | 10.4 / 94.8 | 20.8 / 94.3 | 51.0 / 94.9 | 95.8 / 95.0 |
| earned more | equal | by place | 5.0 / 95.1 | 5.2 / 94.8 | 5.2 / 94.5 | 5.0 / 95.0 | 5.8 / 94.5 |
| earned more | equal | top down | 5.2 / 94.8 | 4.6 / 95.7 | 4.4 / 95.5 | 4.2 / 95.8 | 5.1 / 94.7 |
| earned more | slightly better | by place | 6.9 / 95.9 | 10.7 / 95.2 | 23.3 / 95.0 | 55.7 / 94.7 | 97.4 / 94.9 |
| earned more | slightly better | top down | 7.0 / 94.7 | 11.8 / 95.0 | 26.4 / 94.4 | 61.6 / 95.0 | 98.6 / 95.2 |
| earned more | clearly better | by place | 23.4 / 94.9 | 54.9 / 94.6 | 96.8 / 95.7 | 100.0 / 94.0 | 100.0 / 94.3 |
| earned more | clearly better | top down | 23.1 / 95.8 | 57.7 / 94.7 | 97.2 / 94.5 | 100.0 / 94.3 | 100.0 / 95.3 |
| earned more | same mistakes | by place | 6.6 / 95.2 | 12.7 / 95.5 | 29.9 / 95.7 | 67.0 / 95.0 | 99.4 / 94.9 |
| earned more | same mistakes | top down | 6.5 / 95.4 | 11.7 / 94.6 | 28.7 / 94.8 | 67.4 / 94.5 | 98.9 / 94.5 |
| earned more | almost the same | by place | 7.4 / 95.5 | 14.8 / 94.7 | 41.4 / 94.7 | 86.2 / 95.7 | 100.0 / 95.8 |
| earned more | almost the same | top down | 7.5 / 95.7 | 14.8 / 96.0 | 37.3 / 94.6 | 81.0 / 95.5 | 100.0 / 95.5 |

**Users needed** for 80% power are `(1.96 + 0.84)² V / D²`, with `D` the true difference in clicks per user and `V` the variance of a user's difference; for the A/B test `V` is twice the sum of the two pages' variances, and adjusted each variance is times `1 - r²`, with `r` (0.90 to 0.95) the correlation with the clicks of an earlier period of as many visits. For interleaving the formula and the simulated power agree within 15%.

| World | Clicks | Interleaving | Read off the simulated power | A/B test | A/B test, adjusted |
|---|---|---|---|---|---|
| slightly better | by place | 3,312 | 3,606 | 156,339 | 15,137 |
| slightly better | top down | 2,947 | 3,152 | 389,103 | 70,003 |
| clearly better | by place | 365 | 417 | 18,648 | 1,788 |
| clearly better | top down | 349 | 381 | 50,914 | 9,154 |
| same mistakes | by place | 2,552 | 2,548 | 158,891 | 17,049 |
| same mistakes | top down | 2,288 | 2,363 | 408,411 | 75,267 |
| almost the same | by place | 1,915 | 2,046 | 1,171,969 | 114,605 |
| almost the same | top down | 2,074 | 2,223 | 4,439,961 | 795,949 |

**Something broken**, with equal rankers, by place, 1,000 users, in % of experiments:

| What | Names `new` | Names control | Blocked |
|---|---|---|---|
| the page puts `new` first in 55% of pairs | 27.1 | 0.1 | 100.0 |
| in 60% | 80.2 | 0.0 | 100.0 |
| in 80% | 100.0 | 0.0 | 100.0 |
| one coin for a whole list | 3.1 | 2.6 | 3.4 |
| 10% of all clicks are lost | 2.3 | 2.5 | 0.0 |
| 10% of the clicks on `new`'s items are lost | 0.0 | 99.9 | 0.0 |
| 10% of `new`'s shown items are not logged | 0.0 | 99.7 | 100.0 |
| users who clicked nothing are not logged | 2.1 | 2.8 | 0.0 |
| 20% of lists are logged twice, repeats dropped | 2.1 | 3.2 | 0.0 |
| the same, repeats kept | 2.5 | 2.8 | 0.1 |
| clicks on items both agree on go to `new` | 100.0 | 0.0 | 0.0 |

One coin for a whole list is blocked more often than a fair merge, as the check takes pairs to be independent.

**The A/B test beside it**, equal rankers, clicks: false winners / coverage of the lift. At 100 users, about 50 in an arm, its coverage is below the bar.

| Clicks | 100 | 300 | 1,000 | 3,000 | 10,000 |
|---|---|---|---|---|---|
| by place | 7.8 / 92.2 | 5.9 / 94.0 | 5.5 / 94.4 | 4.9 / 95.1 | 4.9 / 95.1 |
| top down | 7.5 / 92.4 | 5.0 / 95.0 | 4.9 / 95.2 | 5.1 / 94.7 | 5.5 / 94.5 |

## What it does not combine with

Refused before data is read: `by=`, `exposed=`, `date=`, `trend=`, `sequential=`, segment correction, ratios, retention, quantiles, custom statistics, long-term metrics, covariates, priors, `days=`, `method=`, margins (so guardrails) and `missing="skip"`. Refused when the table is read: saved totals, `incr.Exposures`, other than two rankers, two rows for one user and ranker. `role`, `better`, `alternative=`, `alpha=`, `fdr=`, `cap=`, `floor=` and saving work.
