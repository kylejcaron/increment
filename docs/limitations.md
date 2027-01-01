# What the methods cannot do

Every number in a result rests on assumptions. Some of them Increment can check, and then a note or a reason says so. Most of the important ones it cannot. This page lists them, with what was measured where a promise is not kept.

A row without a number has a `reason`; it is not a zero. A check that says `consistent` has shown no fault; it has not shown that there is none.

## What no analysis here can tell you

- **What the table does not hold.** A user without a row is not counted. A table of buyers alone, or of active days alone, compares the wrong people, and nothing says so.
- **Whether the assignment was what you say.** The arm sizes are checked against the shares you declare. A wrong assignment with the right sizes goes unseen. So do users who went missing in both arms alike.
- **Whether users affect each other.** All comparisons assume that one user's version does not change another's outcome. Where it does, assign whole groups (`cluster=`) or let them [take turns](guides/switchbacks.md).
- **Whether whole groups were assigned.** If stores were assigned and you do not say `cluster="store"`, chance differences between stores look like effects. In an experiment on households the p-value went from 8e-127 to 5e-230 without it. No note can tell.
- **Other people and other times.** A result is about the users and days measured. Novelty wears off, seasons change. [Sitewide](guides/sitewide.md) spreads the effect to the days measured, not to next year.
- **Whether you chose the row afterwards.** Metrics without a role are tested one by one and corrected for nothing. Say what decides before you look.
- **Whether an earlier look made you stop.** Without `sequential=` a result is for one reading, at an end fixed beforehand. Reading it daily until it passes gives far more false alarms than 5%.

## Where intervals are too narrow

A 95% interval should hold the truth in 95 of 100 experiments. These cases were simulated and fell short.

| Case | It holds the truth in | Does a note say so? |
|---|---|---|
| a skewed mean, 300 users against 60 | 92% | no |
| a ratio whose denominator is zero for 30% of users, 400 an arm | 93 to 94% | not always |
| a ratio whose average denominator is within the critical value of zero | no interval, reason `weak_denominator` | the row's reason |
| a ratio whose average denominator is 2 to 4 of its standard errors from zero, 60 an arm | less often than promised | yes |
| a covariate, 5 users against 50 | 88% | yes |
| a covariate, 10 users against 100 | 92% | yes |
| a covariate with 10 stores an arm of very different sizes | 93% | yes, below 40 stores |
| a prior, with 3 users an arm | 87.5% | yes, below 30 users |
| a ratio in a switchback of 8 stores of one cycle at 0.8 | 91.4% | yes, the note says intervals can be too narrow |
| a coin at 0.2 with an event in 1 of 20 windows | 92% | yes, below 10 windows with an event |
| a coin at 0.2 whose rarer arm's events rise from 2% to 5% of windows, 8 stores of 12 windows | 73.4% | yes, below 10 windows with an event: run the coin at 0.5 |
| a skewed mean under a coin at 0.2, 4 stores of 40 windows | 92.7% | no: run the coin at 0.5 |
| a fixed count with the arm in 1 of 4 periods, 6 stores of 6 cycles, an event in 2% against 3% of windows | 94.2% | yes, below 10 windows with an event |
| a fixed count shared by 6 stores, the arm in 2 of 3 periods, 12 blocks, 3% against 2% | 88.5% | yes, below 10 windows with an event |
| spend that is mostly zero with a long tail (log-sd 1.5), pairs at 0.5 / 0.8, 6 stores of 6 cycles, 5% against 3% of windows | 82.8% / 80.1% | no |
| not randomized, weighted, 200 people | 92% | yes, when the weights are worth few people |
| logged amounts with about 20 buyers under the new policy | 90% | no |

Outside switchbacks, conversions with few events are tested exactly, so the verdict keeps its promise at every size, and so does the interval of a primary or a guardrail, at the confidence it reads.

[Small samples](guides/small-samples.md) says what to do in each case. Equal arms and more users help everywhere.

## By method

### Means and ratios

- They rest on averages being close to normal. A few huge values break that, most of all in arms of unequal size. A [cap](guides/caps.md) from earlier data helps, and then the answer is about capped values.
- A lift needs a control average above zero. At or below zero the row shows the difference.
- Clusters are compared as wholes. With fewer than 40 in both arms a note says that intervals can be too narrow. At a stricter level 50 came close: with two treatment arms, two primaries and 25 unequal clusters in each arm, some primary was found in 5.2% of experiments without an effect, about two of the simulation's errors above the 5% allowed, and no note says so.
- A ratio shows no interval when an average denominator is within the critical value of zero. The stricter the level, the more often: with three primaries over four treatment arms, a few funnel steps with 16 users an arm at the earlier step show none, though the interval would have held. Split into five segments, most such steps show none.
- With a covariate fitted by regression (several covariates, a category, or `covariate_missing="indicator"`), a ratio is withheld when a denominator's relative error is above 0.15, as `unreliable_lift`. So such a ratio can be withheld where one numeric covariate shows it, and the other way round.
- A plan for a ratio does not count readings that will show no interval: in a ratio whose denominator is zero for half the users and very spread out, 22% of readings with 150 users an arm show none and so find nothing, which the plan's power leaves out.

### Conversions

- The exact test keeps its promise at the `alpha` you choose. At another `alpha`, also a looser one, a finding can be lost: 12 against 22 of 60 is one at 0.05 and none at 0.06. Choose it once.
- A very small `p_value` is a limit, not a measurement: 2e-09 means at most that.
- There is no exact test for more than a billion users in an arm, or below a level of 4e-9.

### Covariates

- They must be fixed before the experiment. A column that the treatment can change takes part of the effect with it. The note about a difference between the arms finds large changes only.
- A category stands for the levels in the table, not for others.
- With gaps in one arm only, `"mean"` and `"zero"` make effects that are not there. See [covariates](guides/covariates.md).

### Percentiles

- One value for each user, one look, at the end. No segments, no days, no covariate, no guardrail.
- The 0.9 quantile needs 36 users in each arm at `alpha=0.05`. Values that many users share make the interval much wider.
- With 500 against 4,500 users at the 0.95 quantile the 5% false alarms fell unevenly: 3.6% on one side, 1.6% on the other.

### Segments

- About 10% of the segments reported as changed are false alarms, if values are close to normal. With revenue-like values and 900 against 100 users in each of ten segments, some segment is reported in 34% of experiments without any effect; with 180 against 20, in 50%.
- The test for a difference between segments and the comparison of two segments allow for errors measured on few units, by each segment's degrees of freedom; rows without them, such as a table without `diff_df`, a conversion decided by its counts or an encouragement's effect on takers over single users, are taken as known. With revenue-like values a difference in lift is still found too often in small segments: in 13.6% of experiments without one, at ten segments of 20 users an arm. Where a small arm varies three times as much as a large one (5 against 20 users, ten segments), the test finds a difference clearly more often than 5%. `incr.heterogeneity.test_power` takes errors as known, and a pair's plan promises a few points too much at 5 users an arm a segment.
- A segment must be known before the experiment. A split by something the treatment changed compares unlike users.
- Few segments hide real differences.
- A ratio's segment whose average denominator is within the critical value of zero shows no interval. `incr.heterogeneity` leaves it out, with the reason `weak_denominator`, where that is so at the row's own level, before any selection; the spread over all segments is then not known (`lost_to_outcomes`), and a difference that only such a segment shows is missed. A segment left out has no `shrunk`; one that takes part can carry the same reason for its own interval, where only the selection withheld that.

### Days and windows

- Rows by day are for watching. They read `monitoring` and conclude nothing.
- Days count from midnight, in UTC unless you say otherwise. There are no windows by the hour.
- A window without an end (`band=7`) gives early users more days than late ones.
- The last week against the first, a ratio of two windows, read a change where there was none, where 5% is promised, in about 6% of simulated experiments with 60 users an arm and near 5% with 400, for counts; for amounts, with 60 users most such rows show no interval, and those that do are wrong clearly more often than promised; with 400, 6% to 8% were wrong. With few users and most at zero the row reads `unavailable`, with its reason: wait for more users.
- That ratio asks whether the percentage fades, the difference in amounts whether the amount added fades. When the baseline changes with age, one moves without the other, and neither is the judge: choose before looking.
- When users entered within a few days, the weeks since entering are weeks of the calendar, and that ratio reads a season that changes the effect as a change with age. Entry over several weeks weakens this and does not remove it.

### Looks while it runs

- The shares of the arms must stay the same. In 1,000 simulated rollouts from 2% to 25% treated, without an effect but with a metric that grew, every one was called different. A clear change of shares blocks; a small one goes unseen.
- Earlier values must not change. A look is refused when they did.
- On Snowflake, BigQuery and other warehouses a later look from a log can be refused as `changed_look` though no user changed. The warehouse can add a user's rows in another order, and a total of amounts with fractions or refunds, or an average, can then differ in its last digits. Totals of whole numbers, such as cents, are safe there. On DuckDB and PostgreSQL a user's amounts are added in the order of their values, so this cannot happen. A table of your own with one row per user is read as given: its totals must be the same at every look.
- `"exact"` holds at every look. `"asymptotic"` does not have that proof: it kept to 5% in the simulated cases from 20 users an arm, and to 5.5% where the arms lie otherwise than planned.
- With skewed values in unequal arms it leaves users of the larger arm out, so it is slow. A revenue that is zero for 90% of users, halved in a 5% canary, was seen within 5,000 users in 7 of 100 runs.
- There is no guard for a job that writes one arm more than a day late.

### Planning

- A plan is as good as the numbers it starts from. From 1,000 users of whom 5% buy, one plan in three has less than 70% power where 80% was asked. A note gives the range.
- It assumes that a lift multiplies every value.
- A plan's days rest on past entry events, never projected past them, or on one number a week, and count only the windows the plan is given: [how many days](guides/planning.md#how-many-days).
- If a trigger can fire days after assignment, those days are not counted, as a window starts at the trigger: run the experiment longer by the longest delay you expect.
- A plan without `traffic=`, or from a baseline with no weeks, reads its baseline as given. Users of a short run can differ from those of a long one: in a made-up log, a plan read over one week and run over eight had 0.70 power where 0.80 was planned; for a metric without a window, read over eight and run over one, far less still.
- The weeks of a past table say nothing of a season or of growth between the past and the run: where buying is lower in the run than it was in the past, a plan finds its effect less often than asked.
- At most 12 weeks of a past table are read, so a longer run rests on the 12th.
- Where a rate rises with the length of the run, a plan with `traffic=` finds its effect a little less often than asked.
- The number of looks does not follow the days: declare `looks=` as you will look.
- It takes values to be close to normal. With skewed values, such as revenue that is zero for half the users, the test finds a lift more often than planned when arms are small or unequal. It rarely finds less, and then by little.
- A lift so large that its planned error on the log scale is above a quarter, about +100% at 80% power, is found less often than planned: 0.67 where 0.80 was planned with 10 users an arm and a spread as large as the average.
- With few whole clusters a plan promises too much: where users' values vary as much as their average, in clusters of 10 that are a little alike (intraclass correlation 0.05), 0.75 is found where 0.80 is planned with 8 clusters an arm (+87%), and 0.78 with 20 (+43%).
- With several covariates or a category, the plan counts Welch's t, while the analysis's regression uses fewer degrees of freedom. How far apart the two are has not been measured.
- With `margin_diff=` and two covariates in small arms a plan promises a little too much.
- An average of zero or below cannot be planned. Where a metric's average is small against its `margin_diff=`, as profit for each user can be, only the size and the power for no effect can be relied on: a plan for a gain asks for too many users, and `incr.mde` is refused.
- For switchbacks it promises too much from small pilots, for a coin with few windows, and for values that are mostly zero under uneven shares. [How much](guides/switchbacks.md).

### Switchbacks

- What one period leaves behind for the next is assumed to be gone after `washout`. Nothing in the result can check that.
- The number of independent stores, cycles or windows counts, not the number of orders. One store with a schedule of pairs has nothing to be compared with.
- A switchback's difference and lift are about these stores and cycles. Where the effect differs between stores, its interval is for their average, and holds the average of other stores somewhat less often.
- A switchback cycle with more than 64 periods for control and an arm is tested by Student's t, not over its schedules.
- There are no segments, looks or secondaries. Only a coin can `pass`, as the arm sizes of the other schedules cannot be checked.
- With few windows that have an event and uneven shares of the windows, a guardrail whose margin is the true effect can pass it: in 26.0% of runs with the arm in 1 of 4 periods (6 stores of 6 cycles, 2% against 3%), where 5% is promised. With spend that is mostly zero with a long tail, pairs pass it in up to 25%. Pairs with rare events pass it too often as well, though their intervals hold. Student's t alone did the same before; the note `few_events` names the conversions with uneven shares; pairs get no note.

### Encouragement

- The effect of taking it up (`late`) is right only if the encouragement works through nothing else. You state that; no data shows it.
- It is the effect on those who act because of the encouragement, not on everybody.
- When few do, there is no number.

### Two rankers in one list

- It names a winner, not an effect size. The lift is of what users chose in the merged list, not of what a rollout would change, so there is no margin and no guardrail.
- A merge takes items from each list one by one. What a ranker does with the list as a whole, such as variety or layout, is lost.
- Side by side, a small difference between rankers can look large: users pick between items next to each other.
- A slow ranker is not seen, since each user waits for both. A group kept on the present list alone can show a much slower one.
- A winner here can lose an A/B test, as the two ask different questions. Confirm a change that matters with an ordinary experiment.
- A choice the user would have made anyway, such as ordering the usual again by clicking it, is credited to whoever placed the item.
- Amounts such as order value are not meant to be read. The check for whole numbers stops an amount with decimals, not one in whole cents, and a few large values can make a difference look sure. Compare a yes or no column, such as "bought".

### Not randomized

- The answer is right only if the columns you name explain every reason for the choice that also moves the outcome. That can never be shown. On public data on job training, where an experiment gave the true answer of +1,794 dollars, weighting gave -1,137 and -121 for two groups that were not randomized.
- `trim=True` changes whom the answer is about.
- `"dml"` answers mostly for the undecided.
- How strong an unmeasured cause must be is known for conversions only.
- No such result reads `pass`.

### Overlapping experiments

- Not finding an interaction does not show that there is none. It takes far more users than finding an effect.
- Everybody's place in both experiments must be settled before either could act.

### Targeting

- A confirmed ranking looks better than it is. In a small experiment the chosen users can seem to gain two or three times as much above the average as they do. Only a new experiment on them settles it.
- With few shops it seldom confirms: 6 of 10 real rankings with 20 or 40 shops.
- With skewed values and unequal arms the intervals of five groups can hold together only 50 to 80% of the time. A note says so.

### Surrogate indexes

The [long-term row](guides/long-term.md) holds only if four things do. A check on past experiments can show that one failed; it cannot prove that all hold. In a simulation, whose [main rows](guides/long-term.md#how-well-it-does) are in the guide, with experiments of 16,000 users (100,000 for the line through spend) and a usual effect of 0.275 on a control mean of 8, its 95% interval held the truth:

- 47 to 66 times in 100 on the lift (46 to 65 on the difference) where a change also moved the outcome outside the index's columns, by 0.10 or by 0 on average, with a spread of 0.10 between experiments in both;
- 63 to 83 on the lift (64 to 83 on the difference) where the weights are not what moving a column does, because a user's own habits move both;
- 2 on the lift, under 1 on the difference, where the outcome is no straight line in the columns (a line through spend alone, revenue with a step at the first purchase);
- 73 on the lift, 95 on the difference, where an amount added to everyone lifts the experiment's users 30% above the past ones. An outcome multiplied by a factor, as by new prices, puts the difference off and not the lift.

These are no constants: the error a failed condition makes does not shrink with more users, but the interval does, so a larger experiment holds the truth less often. With skewed spend and 500 to 5,000 past users it held 86 to 92 times even with all four in place.

With a role (`incr.long_term(index, role=...)`) the row decides, and its verdict is only as good as the prediction. A change that moves the index's columns one way and the outcome another, such as more early purchases and fewer later ones, can pass a predicted primary and clear a predicted guardrail while the real outcome falls. The sentence under the verdict says that it rests on a prediction; no test of the experiment can see the fault. In a simulation one more user in 100 bought, but repeat revenue fell by 10%: a true loss of 1.2%. At one readout a predicted primary said `better` in about 27% of experiments of 16,000 users, and in 94% of 100,000. Where repeat revenue fell and nothing else moved, a true loss of 3.2%, a predicted guardrail with a 2% margin cleared at one readout in about 34% and 94%. More users make the wrong verdict more certain. Check the index on past experiments, and keep a guardrail on something you measure beside it.

The row is read once or at [looks](guides/looks.md) with `method="asymptotic"`. At looks it is conservative: in a simulation where the four conditions held, the true lift was outside the interval at any of 5 or 15 looks in at most 0.016 of runs, where 0.05 is promised ([method note](https://github.com/kylejcaron/increment/blob/main/docs/development/methods/surrogate.md#at-every-look)). Where the change moves the index's columns, the error of the weights does not shrink as users arrive, so with few past users the interval stops narrowing. Where it moves none, the interval keeps narrowing. Not read yet: whole clusters, an encouragement, units that chose their arm, a switchback, an interleaved experiment, `incr.overlap`, `incr.sitewide`, `trend=`, the exact method of looks, `cap=`, `prior=`, and sizing an experiment on the row.

Segments of a long-term row share the error of the index's weights. The [test for a difference](guides/segments.md), the spread and `incr.heterogeneity.contrast` leave it out, which is right where segments move the same columns. Where they move different columns, these find differences too often, most of all with few past users and a large experiment. A pooled effect and a roll-out hold that error, and take it to move all segments together, so where it does not they are wider than they need be. A full-detail table of segments pools the same way. One without `users_diff_se`, `users_log_lift_se` and `weights_df` gets a note, and its pooled interval can be too narrow. A table whose rows are experiments is compared and pooled by their whole errors. Where experiments share one index's error, the pooled interval can be too narrow, and the test for a difference is conservative.

An index is one value for each user, so a long-term ratio, such as revenue per order, has none. The error of a model that scored a column is not in the interval.

`inputs_shift` compares means only: a column that changed in spread or shape and kept its mean is not seen. `incr.surrogate.check_users` names the fit's own users only when the table is exactly them, not when it holds them among others.

What a check cannot show:

- A weight that is off by a proportion, where most past experiments moved nothing: the gap is in proportion to the effect.
- Effects of both signs, which cancel in the average; the spread and the share beyond their error still show them.
- Anything about changes unlike those checked, or experiments picked for how they came out.
- An index fitted on users of an experiment it is then checked on: the gap comes out too small, and nothing catches it.
- A clean check of few or small experiments shows little; read the interval of the gap.
- A failed condition apart from a small history, since the fitted weights' own error is a gap too.
- Gaps with heavy tails, which the average's interval takes as Normal.
- Where exactly a new experiment's gap will fall. The allowance beside a verdict held it in about 98 of 100 simulated runs or more with four past experiments, and in 92 of 100 with thirty that differ by half their own error.

### Priors

- A chance of being better is as good as the prior. The noise is taken as known, so with few users it is too sure of itself.

### Logged policies

- The chances in the log must be those really used, and the logging policy must not have changed. A policy that learned while it logged is not covered.
- Users must not affect each other, and every action needed a chance of at least 0.05.

### Assignment and bandits

- Weights steer traffic; they do not measure how much better an arm is. Data collected while they change is not an ordinary experiment.
- With 12 results the chance of having picked the right arm read 0.65 and was right half of the time.

### Warehouses

- `observed_through=` is your word that the events are complete up to that day. A table that is late in the middle, not at the end, goes unseen.
- Days are UTC days, or at a fixed number of hours from it. There is no daylight saving time.
- SQL in a definitions file is refused if it would change anything. It can still read whatever your connection may read, so a file from someone you do not trust needs a connection that may read little.
- Some metrics [bring a row for each user](guides/warehouse.md#what-is-fetched) to your machine.
- Tested are DuckDB, PostgreSQL, Snowflake and BigQuery. The last two are tested with tables of a few thousand rows, which says nothing about time or cost on large ones. Other warehouses that Ibis reaches are not tested.
- A step of a funnel on a table of dates loses the order within a day: a row on the day the step before was reached counts as after it.

### Saved files

- A saved plan holds when it was written, and a result says whether it was made with one. The files say so; they do not prove it. Anyone who can write the folder can change them.

## What it does not do yet

What can be combined is in [one table](api.md#what-combines); "no" there is refused before any data is read, with the way around it. Beside that:

- several columns to split by in one call
- a cap that is a percentile of the same data
- a comparison within each stage of a rollout whose shares change
- a decision that reads `pass` for people who were not randomized, or for switchbacks in pairs

## Alpha

Names, defaults and numbers can still change with a release. The methods were checked in [the cases listed here](validation.md), and are certified in none.
