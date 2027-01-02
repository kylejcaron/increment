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
| the same with half zeros and far more skewed values, 60 an arm | 76% | yes |
| a covariate, 5 users against 50 | 88% | yes |
| a covariate, 10 users against 100 | 92% | yes |
| a prior, with 3 users an arm | 87.5% | yes, below 30 users |
| a switchback in four stores | 87% | yes, below 20 stores |
| the same, with the order drawn at 0.8 and not 0.5 | 59% | the same note |
| a coin at 0.2 with an event in 1 of 20 windows | 92% | yes, below 10 windows with an event |
| not randomized, weighted, 200 people | 92% | yes, when the weights are worth few people |
| logged amounts with about 20 buyers under the new policy | 90% | no |

Conversions with few events are tested exactly, so the verdict keeps its promise at every size, and so does the interval of a primary or a guardrail, at the confidence it reads.

[Small samples](guides/small-samples.md) says what to do in each case. Equal arms and more users help everywhere.

## By method

### Means and ratios

- They rest on averages being close to normal. A few huge values break that, most of all in arms of unequal size. A [cap](guides/caps.md) from earlier data helps, and then the answer is about capped values.
- A lift needs a control average above zero. At or below zero the row shows the difference.
- Clusters are compared as wholes. With fewer than 40 in both arms a note says that intervals can be too narrow. At a stricter level 50 came close: with two treatment arms, two primaries and 25 unequal clusters in each arm, some primary was found in 5.2% of experiments without an effect, about two of the simulation's errors above the 5% allowed, and no note says so.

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
- The test for a difference between segments takes each segment's error as known. With ten segments of 5 users an arm it finds a difference in 16.5% of experiments that have none.
- A segment must be known before the experiment. A split by something the treatment changed compares unlike users.
- Few segments hide real differences.
- Where one arm is much smaller, the pooled effect of lifts still reads a little low over a hundred or more segments or experiments: with 1,600 control and 400 treated users in each of 100, its 95% range held the truth in 92% of simulated sets.
- A typed table without `n_control` and `n_treatment` weights each row by its error. With skewed values and 9,000 control against 1,000 treated users a row, the pooled effect's 95% range then held the truth in 87% of sets at 10 rows and 11% at 100.

### Days and windows

- Rows by day are for watching. They read `monitoring` and conclude nothing.
- Days count from midnight, in UTC unless you say otherwise. There are no windows by the hour.
- A window without an end (`band=7`) gives early users more days than late ones.

### Looks while it runs

- The shares of the arms must stay the same. In 1,000 simulated rollouts from 2% to 25% treated, without an effect but with a metric that grew, every one was called different. A clear change of shares blocks; a small one goes unseen.
- Earlier values must not change. A look is refused when they did.
- On Snowflake, BigQuery and other warehouses a later look from a log can be refused as `changed_look` though no user changed. The warehouse can add a user's rows in another order, and a total of amounts with fractions or refunds, or an average, can then differ in its last digits. Totals of whole numbers, such as cents, are safe there. On DuckDB and PostgreSQL a user's amounts are added in the order of their values, so this cannot happen. A table of your own with one row per user is read as given: its totals must be the same at every look.
- `"exact"` holds at every look. `"asymptotic"` does not have that proof: it kept to 5% in the simulated cases from 20 users an arm, and to 5.5% where the arms lie otherwise than planned. It takes one treatment arm.
- With skewed values in unequal arms it leaves users of the larger arm out, so it is slow. A revenue that is zero for 90% of users, halved in a 5% canary, was seen within 5,000 users in 7 of 100 runs.
- There is no guard for a job that writes one arm more than a day late.

### Planning

- A plan is as good as the numbers it starts from. From 1,000 users of whom 5% buy, one plan in three has less than 70% power where 80% was asked. A note gives the range.
- It assumes that a lift multiplies every value.
- It cannot size a guardrail with `margin_diff=`.
- For switchbacks it promises too much from small pilots, for a coin with few windows, and for values that are mostly zero under uneven shares. [How much](guides/switchbacks.md).

### Switchbacks

- What one period leaves behind for the next is assumed to be gone after `washout`. Nothing in the result can check that.
- The number of independent stores, cycles or windows counts, not the number of orders. One store with a schedule of pairs has nothing to be compared with.
- There are no segments, looks or secondaries. Only a coin can `pass`, as the arm sizes of the other schedules cannot be checked.

### Encouragement

- The effect of taking it up (`late`) is right only if the encouragement works through nothing else. You state that; no data shows it.
- It is the effect on those who act because of the encouragement, not on everybody.
- When few do, there is no number.

### Two rankers in one list

- It names a winner, not an effect size. The lift is of what users chose in the merged list, not of what a rollout would change, so there is no margin and no guardrail. In [simulations](guides/interleaving.md#how-it-was-checked) two rankers that shared 9 of 10 results showed a clear lift of 6.8%, where a rollout would have given 0.8%.
- A merge takes items from each list one by one. What a ranker does with the list as a whole, such as variety or layout, is lost.
- Side by side, a small difference between rankers can look large: users pick between items next to each other.
- A slow ranker is not seen, since each user waits for both. A group kept on the present list alone can show a much slower one.
- A winner here can lose an A/B test, as the two ask different questions. Confirm a change that matters with an ordinary experiment.
- A choice the user would have made anyway, such as ordering the usual again by clicking it, is credited to whoever placed the item. Such choices do not fall evenly: they favour the ranker that draws more clicks. See [before you trust a win on orders](guides/interleaving.md#before-you-trust-a-win-on-orders).
- Amounts such as order value are not meant to be read. The check for whole numbers stops an amount with decimals, not one in whole cents, and a few large values can make a difference look sure. Compare a yes or no column, such as "bought".
- The check of `first_picks` sees an unfair page. It does not see clicks lost for one ranker's items only, or credited to the wrong ranker, and either can name a false winner. Compare the present ranker [with itself](guides/interleaving.md#check-the-setup-first) first.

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
- A slope from the past experiments (`check.slope()`) is learned from four or more of them, and only where the index moved beyond its own error and no one experiment alone carried the move; its interval is wide where few experiments moved it, and held the true slope a little less often than its 95%: in a simulation in 93% of histories of four experiments, and in 89% of those of six whose errors differed up to tenfold. The row does not use it, so its interval and verdict are unchanged.
- A slope is a line through zero, learned from the experiments given; kept because the index rose, they teach one nearer to 1 than the truth for an index of `fit`, and for a scored column one toward what the score and the outcome show among users of one arm; it says nothing about changes much larger than the checked ones or of another kind.
- A failed condition apart from a small history, since the fitted weights' own error is a gap too.
- Gaps with heavy tails, which the average's interval takes as Normal.
- Where exactly a new experiment's gap will fall. The allowance beside a verdict held it in about 98 of 100 simulated runs or more with four past experiments, and in 92 of 100 with thirty that differ by half their own error.

### Priors

- A chance of being better is as good as the prior. The noise is taken as known, so with few users it is too sure of itself.

### Logged policies

- The chances in the log must be those really used, and the logging policy must not have changed. A policy that learned while it logged is not covered.
- Users must not affect each other, and every action needed a chance of at least 0.05.

### Assignment and bandits

The numbers come from simulated bandits whose true rates are known: three arms and a yes-or-no goal, or for the bar case two arms, a cost and a quality bar. They run 10 updates unless said (12 at 408 units in the bar case), 400 bandits a row and 100 at 200,000 units, and come out again with `uv run python -m validation bandit_groups`, which takes about an hour on eight cores. The times in seconds further down are not among them: they were measured once, on the machine named there. Regret is what a yes-or-no goal loses against giving every unit its best arm, averaged over units. In the table of regret, groups are shown as a share of what one set of weights loses: under 100% is a gain.

Cases are named by what the best arm does. Where the best arm is the same for every unit, the cases are: one arm is best for everyone; visits raise every arm's rate by the same amount; visits multiply every arm's rate alike; all arms are equally good.

- Weights steer traffic; they do not measure how much better an arm is. Data collected while they change is not an ordinary experiment.
- With 12 results the chance of having picked the right arm read 0.65 and was right half of the time.
- Where the best arm is the same for every unit, groups cost little: at worst 1.6% more regret than one set of weights (visits multiply every arm's rate alike, 20,000 units, 50 updates).
- Groups gain little at 2,000 units: where the best arm differs, regret with groups is 95.2% to 100.0% of one set's. Regret by groups, as a share of one set's, after 10 updates:

| Case | 2,000 units | 20,000 units | 200,000 units |
|---|---|---|---|
| The best arm differs by plan, strongly | 96.0% | 51.2% | 38.5% |
| The best arm differs by plan, weakly | 99.9% | 93.2% | 42.6% |
| The best arm changes from 6 visits on | 95.2% | 47.5% | 36.9% |
| The best arm changes smoothly with visits | 99.3% | 93.0% | 59.2% |
| The best arm differs only for pro users with 5 visits or more | 100.0% | 98.9% | 56.4% |

- A group can appear by chance: where the best arm is the same for every unit, groups appear at no more than 1.3% of updates at 2,000 and 20,000 units (visits multiply every arm's rate alike, 20,000 units, 10 updates), and in 10.7% of bandits at some time in that row. With visits multiplying every arm's rate alike at 200,000 units, groups appear at 1.6% of updates and in 12.0% of bandits.
- A confident group is not always right: where the best arm differs, 96.8% to 100% of groups that read 0.9 or more for an arm are right at 20,000 units. Where the best arm is the same for every unit, a group is a fluke, and such readings are right only 35% to 83% of the time at 2,000 and 20,000 units, and 63% to 92% at 20,000 units over 50 updates.
- Groups need volume to move traffic to the right arm: where a cheap arm fails a quality bar on hard work only, later traffic on the right arm is 54.1% with groups at 408 units, against 35.8% with one set of weights. The share of later traffic on the right arm (higher is better):

| Units | One set of weights | By groups |
|---|---|---|
| 408 | 35.8% | 54.1% |
| 2,000 | 32.7% | 94.2% |
| 20,000 | 32.0% | 95.0% |

- Where the bar is passed everywhere, groups change later traffic on the right arm by at most 0.1 points either way.
- A column of 50 values added to the properties costs regret where the best arm differs by plan, strongly: 56.4% of one set's at 20,000 units (51.2% in the table of regret). Where the best arm is the same for every unit, regret stays at 99.9% to 100.7% of one set's, and groups appear at fewer updates (visits multiply every arm's rate alike, 20,000 units: 1.2% of updates without the column, 0.6% with it).
- A third arm that joins after the fifth update can cost: where visits multiply every arm's rate alike, regret after it joins is 102.5% of one set's, with groups appearing at 1.6% of updates and in 14.0% of bandits. Where the best arm differs by plan, strongly, it is 41.5%, with groups appearing at 13.0% of updates and in every bandit.
- A call's time grows fast with the properties that arms were handed out by: one call on 1,000,000 units with five properties and three arms, one of them such a property, took 1.03 s (least of three timed calls; Apple M3 Pro, 12 cores, 36 GB, Python 3.12.11, polars 2.2.0). Measured apart on the same machine while other work ran, one call each: about 1.4 s with one such property, 2.0 s with three, and 15 s with all five (21,000 combinations of their values).
- Groups serve units only in the process that called `bandit_weights`; a configuration cannot carry them yet.
- A property that arms were handed out by must stay in `vary_by=`; without it the handing out goes unseen.
- An arm seen at few values of such a property is judged on its raw results, as a call without `vary_by=` would judge it, and is credited with its values' level where its outcome moves.
- Results are compared within the values the package cuts a property into, so a number's effect within one of its ten bands is not removed.

### Warehouses

- `observed_through=` is your word that the events are complete up to that day. A table that is late in the middle, not at the end, goes unseen.
- Days are UTC days, or at a fixed number of hours from it. There is no daylight saving time.
- SQL in a definitions file is refused if it would change anything. It can still read whatever your connection may read, so a file from someone you do not trust needs a connection that may read little.
- Some metrics [bring a row for each user](guides/warehouse.md#what-is-fetched) to your machine.
- Tested are DuckDB, PostgreSQL, Snowflake and BigQuery. The last two are tested with tables of a few thousand rows, which says nothing about time or cost on large ones. Other warehouses that Ibis reaches are not tested.

### Saved files

- A saved plan holds when it was written, and a result says whether it was made with one. The files say so; they do not prove it. Anyone who can write the folder can change them.

### Track record

- Launched changes are assumed to add up without overlap, each unit counted once over the metric's window and nothing later. The total depends on it.
- The record does not check that results measure a metric of one name the same way. A 7-day and a 28-day read of one metric are averaged without a word.
- Under ten experiments the average is noisy (the note `few_experiments` says so), and the forecast and the total lean on the model's assumptions.
- The total's 95% range held 86.5% of the time with a few very large effects at 100 experiments and arms of 9,000 : 1,000, against 95% stated. Its ends are a Normal summary of the sum, given the model's settings, so they are close to, but not equal to, the ends from integrating the model exactly. In the same programmes the truth lay above the range in 13.5% and below it in 0%, so when the range misses, the total understates what the launches added; in none of the programmes with a launch did the whole range lie above the truth. Widening the model's prior did not remove it; the cause is not known.
- With 100 experiments, alike effects and arms of 9,000 and 1,000 units, the next difference held 94.5% of the time, and the average lift held 93.0%, against 95% stated. The note `small_arms` names each such experiment.
- A pooled effect has no correction for experiments with looks (`monitored`), so `record.estimates()` leaves them out.
- A long-term metric (`shared_index`) is not read. The record reads randomized experiments, with or without looks, and switchbacks. An encouragement or interleaved design (`other_design`) measures another effect than giving the change to everyone, so it is left out. A result that is not of a randomized experiment (`not_randomized`), such as an observational one, is left out too.
- A record as of a day reads each experiment as last saved before that day, so a later save does not change an earlier record. An experiment first saved after that day is missing from it (`no_run`).
- An experiment with looks, or with a covariate and uneven arms, needs arm averages, arm errors and counts. An earlier release did not save these, so the experiment is left out with `no_plain_estimate`. Analysing it again and saving the new run under the same name brings it back; a record as of a day before that save still leaves it out.
- An experiment with looks enters the track record's averages as measured, with no correction for stopping at a look. Such an average can look better than the truth when the experiments stopped at a good look, and the record does not correct it. In the simulation, with 30% of 30 experiments looked at up to five times, the average difference held 95.0% of the time, against 95% stated; the study measures only that average, in that one setting.
- A lift is left out where an arm's average is too close to zero for its noise (`unreliable_lift`). That holds for an experiment estimated with a covariate too, even where its own lift looks precise.
- The range of an average lift is not widened for skew, and no note flags skewed arms. Where an experiment's arm errors are known, each lift loses the first part of its lean; what is left is not measured. A clustered experiment has a lift but no error on the log scale, so the record cannot average it (`no_error_on_scale`); a switchback has no lift it can average. Each counts on its difference alone; a switchback's `units` are the windows the launch reached, not users, since its difference is per window. A percentile has a lift but no difference, so its lift is averaged and it never counts in the total. A result saved by an earlier release without arm errors is averaged without that correction.
- One experiment without arm counts, such as a switchback, in `record.estimates()` makes `incr.heterogeneity.test` weight every experiment's difference by its error, also those with uneven arms. It has no lift, so the pooled lift is not affected. Filter it out to weight the other differences by their units.
- The simulation covered a heavily skewed mean only. Not simulated: other metrics (conversions, ratios, percentiles, retention, means that are not skewed), clustered users and several treatment arms. The rule that leaves out a lift too noisy to report rests on a derivation, not on a simulation (method note, section 2).

The [guide](guides/track-record.md) shows the calls, and [what was measured](https://github.com/kylejcaron/increment/blob/main/docs/development/methods/program.md#10-what-was-measured) in the method note gives the simulation's settings and the ranges each setting counts.

## What it does not do yet

What can be combined is in [one table](api.md#what-combines); "no" there is refused before any data is read, with the way around it. Beside that:

- several columns to split by in one call
- a cap that is a percentile of the same data
- a comparison within each stage of a rollout whose shares change
- a decision that reads `pass` for people who were not randomized, or for switchbacks in pairs

## Alpha

Names, defaults and numbers can still change with a release. The methods were checked in [the cases listed here](validation.md), and are certified in none.
