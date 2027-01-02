# Two rankers in one list: interleaving

You have two rankers and want to know which one users choose from. Mix their results into one list, show it to every user, and count what each ranker's items earned. Each user is compared with themselves, so this needs [far fewer users](#how-it-was-checked) than an A/B test that gives each user one ranker. It names a winner, not [how much a rollout would change](../limitations.md#two-rankers-in-one-list).

[An example notebook](../examples/interleaving.md) goes from a click log to a decision, with charts.

Credit a click to the ranker that placed the item, by [the steps of the merge](#mix-the-lists). An item that both rankers would place next belongs to neither: leave its clicks out. So does an item added after the other list has run out. A user who clicked only such items has 0 for both.

## Mix the lists

An ordinary experiment decides who gets a merged list. Give some users arms such as `alone` and `mixed` ([assignment](assignment.md) shows how). `incr.assignment.interleave` merges the two rankers' lists for a user in `mixed`. It takes the experiment, the user, a request id (one per list you show) and the two lists:

```python
merged = incr.assignment.interleave(
    "ranking",
    "user-6",
    "req-81",
    {"current": ["a", "b", "c", "d"], "new": ["b", "a", "e", "c"]},
)
merged.shown
```
```text
('b', 'a', 'e', 'c', 'd')
```

`shown` is the list to show, in order. The rankers are `current` and `new`; use your own two names.

`interleave` merges the two lists in these steps. At each step, take the next item of each list that is not placed yet:

- If the two differ, they are a competing pair. Both are placed, a coin decides which is first, and each belongs to its ranker. Draw a new coin for every pair.
- If they are the same item, place it once. It belongs to neither, and there is no pair to count.
- When one list has run out, place the rest of the other. Those items belong to neither.

## What to log

**When you show a list,** log a row for each item shown: the row of `merged.rows()`, with the user's id added.

```python
merged.rows()[1]
```
```text
{'experiment': 'ranking', 'request': 'req-81', 'item': 'a', 'position': 1, 'ranker': 'current', 'pair': 0}
```

`position` counts from 0. `ranker` and `pair` are `None` for an item that belongs to neither. Log them now: later, nobody can tell from the clicks alone which ranker placed an item.

**When a user clicks,** log the user, the request id and the item. Log the time too if you will read [orders](#orders).

**On a reload,** call `interleave` again with the same request id and the same two lists: it gives the same merged list. If a list may have changed, keep the merged one and show that. **For a second page,** do the same with the two whole lists, and log only the rows of the page you show.

## From your log to the table

Here are three users who saw one list each. `cat` clicked nothing:

```python
shown = pl.DataFrame(
    [
        ("ann", 1, 0, "a", "current", 0),
        ("ann", 1, 1, "b", "new", 0),
        ("ann", 1, 2, "c", None, None),
        ("bob", 2, 0, "d", "new", 0),
        ("bob", 2, 1, "a", "current", 0),
        ("bob", 2, 2, "e", "new", 1),
        ("bob", 2, 3, "b", "current", 1),
        ("cat", 3, 0, "b", "new", 0),
        ("cat", 3, 1, "a", "current", 0),
    ],
    schema=["user", "request", "position", "item", "ranker", "pair"],
    orient="row",
)
clicked = pl.DataFrame(
    [("ann", 1, "b"), ("ann", 1, "c"), ("bob", 2, "a"), ("bob", 2, "e"), ("bob", 2, "b")],
    schema=["user", "request", "item"],
    orient="row",
)

credit = incr.interleaving.credit(shown, {"clicks": clicked}, unit="user")
credit
credit.to_frame()
```
```text
3 users with a competing pair, 4 pairs; first picks: current 1, new 3
clicks: 4 credited; 1 on an item of no ranker
shape: (6, 3)
┌──────┬─────────┬────────┐
│ user ┆ ranker  ┆ clicks │
│ ---  ┆ ---     ┆ ---    │
│ str  ┆ str     ┆ u32    │
╞══════╪═════════╪════════╡
│ ann  ┆ current ┆ 0      │
│ ann  ┆ new     ┆ 1      │
│ bob  ┆ current ┆ 2      │
│ bob  ┆ new     ┆ 1      │
│ cat  ┆ current ┆ 0      │
│ cat  ┆ new     ┆ 0      │
└──────┴─────────┴────────┘
```

`credit.to_frame()` is the table for `incr.analyze`, and `credit.first_picks` goes into `incr.Interleaved`. `cat` clicked nothing and stays in with 0, so the means are not too high.

- **On an item of no ranker:** the click on `c` counts for nobody.
- **In no shown list:** the click's request and item are in no list you logged, or in a list left out. For an order, this is said of its last click.
- **Lists left out:** a list that puts one item two ways, or two items in one place, is not counted. Find the fault in your log first.
- A list logged twice counts once. A click logged twice counts twice, so remove repeats first.
- For other column names give `item=`, `request=` or `time=`. The tables are dataframes of one library, or all in a warehouse.

## Orders

An order seldom carries the list's id. Give the orders table without `request`, and a `time` in every table:

```python
from datetime import datetime, timedelta

clicks_at = clicked.with_columns(time=datetime(2026, 3, 1, 12))
orders = pl.DataFrame(
    {
        "user": ["ann", "ann", "bob", "bob", "cat"],
        "item": ["b", "c", "a", "e", "b"],
        "time": [datetime(2026, 3, day, 13) for day in (1, 1, 3, 11, 2)],
    }
)
events = {"clicks": clicks_at, "orders": orders}
incr.interleaving.credit(shown, events, unit="user")
incr.interleaving.credit(shown, events, unit="user", within=timedelta(days=7))
```
```text
3 users with a competing pair, 4 pairs; first picks: current 1, new 3
clicks: 4 credited; 1 on an item of no ranker
orders: 3 credited; 1 on an item of no ranker; 1 with no click of their own behind them
    after their click: 1 within an hour, 1 within a week, 1 later than a week
3 users with a competing pair, 4 pairs; first picks: current 1, new 3
clicks: 4 credited; 1 on an item of no ranker
orders: 2 credited; 1 on an item of no ranker; 1 with no click of their own behind them; 1 more than 7 days after their click
    after their click: 1 within an hour, 1 within a week
```

An order goes to the user's last click on that item before it, and a click has one order at most. (A table of views with `request` counts like one of clicks: leave it out if a view should not earn an order.) If that click was in no shown list, or there was none, nobody gets the order: `cat` never clicked `b`. `within=` is the longest time from the click to its order.

### Before you trust a win on orders

**Do not launch on a win on orders alone: confirm it in an A/B test.** Two things can name the wrong winner:

- **Orders that would have come anyway,** such as the weekly reorder, go to the ranker that draws more clicks. A limit with `within=` lowers that and does not end it.
- **A limit works against the ranker whose items take longer to buy.** It can make the better one lose.

In simulated experiments of 2,000 users, a fifth of the clicked items were bought anyway. "Better" is 30% more orders from the same clicks:

| Limit | Equal rankers: either wins | New only draws 30% more clicks: new wins | New is better, all orders take a week: new wins | New is better, only its orders take a week: new loses |
|---|---|---|---|---|
| none | 6% | 97% | 93% | 0% |
| 7 days | 5% | 53% | 87% | 80% |
| 1 day | 5% | 7% | 33% | 100% |

A fair answer is 5% in the first column, 2.5% in the second and 0% in the last. Where new drew more clicks and nothing else, and no order came anyway, it won in 2% of experiments at every limit. Another draw of simulated users moves these figures by up to about 5 points.

Many orders long after their click are a sign of orders that come anyway, not a proof, as slow purchases look the same. Choose a limit before you look at the result by ranker, and only if you know that both rankers' items are bought about as fast.

If your team credits orders by another rule, build [the table](#the-table) yourself and give it to `incr.analyze`.

## The table

One row per user and ranker, and one column per metric: what that ranker's items earned from that user. `credit.to_frame()` is such a table.

| `user` | `ranker` | `clicks` |
|---|---|---|
| 1 | current | 3 |
| 1 | new | 1 |
| 2 | current | 0 |
| 2 | new | 2 |
| 3 | new | 4 |

- A user with a row for one ranker only has 0 for the other. User 3 has 0 for `current`. That 0 is then treated like a written one: `floor=1` makes it 1.
- A user with no row is not counted. A user who saw the list and clicked nothing needs a row with 0.
- An empty value in a row that is there refuses the call. `missing="zero"` on the metric counts it as 0.
- Two rows for one user and ranker are refused: add a user's rows up for each ranker first.

A metric is a count, `incr.mean(column)`, or a yes or no, `incr.conversion(column)`. The table is a dataframe or a warehouse table.

## The decision

Here are 200 users, of whom some click much more than others, and a new ranker that earns more clicks:

```python
rng = np.random.default_rng(1)
users = np.arange(200)
activity = rng.gamma(2.0, 1.0, 200)
clicks = pl.DataFrame(
    {
        "user": np.tile(users, 2),
        "ranker": np.repeat(["current", "new"], 200),
        "clicks": np.concatenate([rng.poisson(activity), rng.poisson(1.25 * activity)]),
    }
)
fair = incr.Interleaved(first_picks={"current": 2988, "new": 3012})
incr.analyze(
    clicks,
    unit="user",
    arm="ranker",
    control="current",
    design=fair,
    metrics=[incr.mean("clicks", role="primary", better="higher")],
)
```
```text
metric  arm  control  treatment  effect  effect_lower  effect_upper  p_value  finding
clicks  new  1.9250   2.2700     0.1792  0.0210        0.3617        0.0255   better
effects are lifts, relative to control; 95% intervals
decision: pass
arm sizes: consistent with each unit drawn on its own at these shares
note: every user saw both arms in one list: an effect says whose items users chose there, not what a rollout would change
note: the arm sizes are the competing pairs in which each arm's item was placed first: current 2,988, new 3,012; a fair merge gives each about half
```

The `new` ranker's items earned 2.27 clicks per user against 1.93 for `current`: a lift of 18%, and lifts from 2% to 36% still fit the data. The line `arm sizes` is the check on `first_picks`, not a count of users: the merge placed each ranker first about as often. The first note says what the number is not, and `pass` says that the primary metric is better under a fair merge.

## What `first_picks` is for

A fair merge puts each ranker's item first in half of the pairs. Items higher up are chosen more often, so a merge that favours one ranker makes that ranker look better.

`credit.first_picks` counts, for each ranker, the pairs in which its item was placed first, over every list in `shown`, clicked or not. If you count them yourself, name the rankers as the `ranker` column does, and count a pair whose second item fell below the page for the item that was shown.

| You give | The result |
|---|---|
| counts that split about in half | a verdict that follows the rows, such as `pass` |
| counts that do not (a fair merge is flagged at most 1 time in 1,000) | `block` with `allocation_mismatch`: find the fault in the merge or the log first |
| nothing | the same rows, but no verdict can be `pass`, as nothing shows that the merge was fair; a primary that is inconclusive or worse still blocks |

With few pairs only a large bias is found.

If your lists were not merged by `interleave`, check that they follow [the same steps](#mix-the-lists). The check takes the pairs to be drawn one by one, so with one coin for a whole list a fair merge can be flagged.

## Yes or no, and one vote per user

A count lets a few heavy users weigh a lot. Two other columns give each user one say. Make them from the same table:

- "Any click": `pl.col("clicks") > 0`.
- "This ranker earned more than the other": `pl.col("clicks") > pl.col("clicks").sum().over("user") - pl.col("clicks")`. A tie is a no for both.

```python
votes = clicks.with_columns(
    any_click=pl.col("clicks") > 0,
    earned_more=pl.col("clicks") > pl.col("clicks").sum().over("user") - pl.col("clicks"),
)
incr.analyze(
    votes,
    unit="user",
    arm="ranker",
    control="current",
    design=fair,
    metrics=[incr.conversion("any_click"), incr.conversion("earned_more")],
)
```
```text
metric       arm  control  treatment  effect  effect_lower  effect_upper  p_value  finding
any_click    new  0.7550   0.8200     0.0861  -0.0130       0.1976        0.0906   inconclusive
earned_more  new  0.3550   0.4250     0.1972  -0.1279       0.6589        0.263    inconclusive
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
arm sizes: consistent with each unit drawn on its own at these shares
note: every user saw both arms in one list: an effect says whose items users chose there, not what a rollout would change
note: the arm sizes are the competing pairs in which each arm's item was placed first: current 2,988, new 3,012; a fair merge gives each about half
```

Neither is clear here, where the count was. Choose the metric that decides before you look, and give it `role="primary"`.

A note says when fewer than 20 users are compared, or when a yes or no differs within fewer than 20 users. The intervals can then be too narrow.

## Check the setup first

- **Compare the present ranker with itself, both lists shuffled a little.** Swap some neighbours in each list at random, each list by its own draws and at the same rate. Neither side should win. Two identical lists have no competing items, so they test nothing; and a shuffle of one list only makes that side worse. The healthy outcome is a finding of `inconclusive`. Give the metric no role here, since a primary that is inconclusive reads `block`. A finding of `better` or `worse` (`higher` or `lower` without `better=`) points to a fault in the merge, the log or the counting. Chance alone gives such a finding in about 1 of 20 runs.
- **Keep a small group on the present list alone,** beside the group with merged lists. Compare the two groups as an ordinary experiment (`arm="group"`, what each user did on the whole page). This can show that the merged page is much slower or does harm. A small group finds only large differences, and the merged page holds only part of the new ranker's items, so finding nothing does not show that the new ranker is safe.

## How many users

Size the test from a pilot: a small experiment with **the two rankers you want to test**, run for as long as the test will run. Users seen for longer click more, and the plan counts users like the pilot's. The [setup check](#check-the-setup-first) is not a pilot, as its two lists differ in another way than your rankers: it can ask for far too many users or too few.

Some hundreds of users are enough. In simulations with about two clicks per ranker and 300 pilot users, for eight pilots in ten the users needed were 0.8 to 1.1 times the number planned; with 50 pilot users, 0.6 to 1.2 times. Far fewer users, or a few who click most, give the plan the note `small_pilot`.

The pilot is a table that `incr.analyze` reads. Here it is simulated:

```python
rng = np.random.default_rng(2)
activity = rng.gamma(2.0, 1.0, 2000)
per_user = pl.DataFrame(
    {
        "user": np.tile(np.arange(2000), 2),
        "ranker": np.repeat(["current", "new"], 2000),
        "clicks": np.concatenate([rng.poisson(activity), rng.poisson(1.1 * activity)]),
    }
)
pilot = incr.Baseline.from_data(
    per_user,
    incr.mean("clicks"),
    unit="user",
    arm="ranker",
    control="current",
    design=incr.Interleaved(),
)
incr.mde(pilot, n_total=5000)
```
```text
InterleavedPlan(n_total=5000, lift=0.04271 (+4.271%) in the merged list, power=0.8, alpha=0.05,
                alternative='two-sided', pilot_units=2000)
```

With the 5,000 users you have, this is the smallest lift that the test finds 8 times in 10. To ask for the users a lift needs, or the chance that your users find it:

```python
incr.sample_size(pilot, lift=0.03)
incr.power(pilot, lift=0.03, n_total=5000)
```
```text
InterleavedPlan(n_total=10066, lift=0.03 (+3%) in the merged list, power=0.8, alpha=0.05,
                alternative='two-sided', pilot_units=2000)
InterleavedPlan(n_total=5000, lift=0.03 (+3%) in the merged list, power=0.5058, alpha=0.05,
                alternative='two-sided', pilot_units=2000)
```

`diff=` takes the effect in clicks per user instead. `n_total` counts users, and each sees both rankers, so there is no `allocation=`. With a spec, the size is for the test the metric gets there.

- **The lift is the one in the merged list**, not what a rollout would change. In the [simulations](#how-it-was-checked) it was 1.6 to 9 times a rollout's, and more where users read from the top.
- A pilot that had a winner serves too. Its lift is taken out of a count; for a yes or no it is allowed for, not taken out.
- A plan for a large lift, for a yes or no, or from a pilot that the present ranker won, asks for more users than needed.
- For ["earned more than the other"](#yes-or-no-and-one-vote-per-user), give `diff=`: a win for one ranker lowers control's average, so a lift of it is not what it seems.

### Before a pilot

Without a merged list yet, count on your logs how many clicks a user would give one ranker or the other. Take past requests, and for each the list each ranker would have shown. Merge them, keep the first ten, and credit what the user clicked then:

```python
past = [
    ("ann", "req-1", ["a", "b", "c", "d"], ["b", "e", "a", "f"]),
    ("bob", "req-2", ["g", "h", "i", "j"], ["i", "g", "k", "h"]),
    ("cat", "req-3", ["a", "c", "e", "g"], ["c", "a", "g", "e"]),
]
clicked = pl.DataFrame(
    [("ann", "req-1", "a"), ("ann", "req-1", "e"), ("bob", "req-2", "i")],
    schema=["user", "request", "item"],
    orient="row",
)
shown = pl.DataFrame(
    [
        row | {"user": user}
        for user, request, current, new in past
        for row in incr.assignment.interleave(
            "ranking", user, request, {"current": current, "new": new}
        ).rows()[:10]
    ],
    infer_schema_length=None,
)
counted = incr.interleaving.credit(shown, {"clicks": clicked}, unit="user").to_frame()
k = counted["clicks"].sum() / shown["user"].n_unique()  # counted clicks per user
lift = 0.03
k, round(31 / (k * lift**2))  # users needed, roughly
```
```text
(1.0, 34444)
```

Use the requests of as many days as the test will run. `31 / (k * lift**2)` is for an 80% chance to find the lift at `alpha=0.05`, two-sided. In the eight simulated cases it asked for about a third to two thirds more users than needed. Replace it with a pilot when you have one.

## How it was checked

On simulated users, not on real ones. Each user has tastes of their own, some click far more than others, and most come back. Each visit has 40 new items, and the page shows 10. Both rankers try to guess what the user likes, and the better one errs less. Every list went through `interleave`, was counted by the same rule and went to `incr.analyze`.

**It seldom names a false winner.** With two equally good rankers, clicks named a winner in 4 to 6% of experiments, from 100 to 10,000 users; 5% is what a 95% interval allows. The interval held the true lift in 94 to 96%.

**It needs far fewer users than an A/B test.** These are the users needed for an 80% chance to find the better ranker:

| The new ranker is | Interleaving | A/B test | A/B test, adjusted |
|---|---|---|---|
| slightly better | 3,300 | 156,000 | 15,000 |
| clearly better | 370 | 18,600 | 1,800 |
| almost the same: 9 of 10 results shared | 1,900 | 1,170,000 | 115,000 |

"Adjusted" is an A/B test that also uses each user's [earlier clicks](cuped.md). It is a best case, with as many earlier visits as visits in the test. Where users read the page from the top and often stop after a click, the A/B test needed still more.

**A clear win can be a small gain.** The lift inside one list was always larger than what a rollout would give:

| The new ranker is | Lift in the merged list | Lift of a rollout |
|---|---|---|
| slightly better | +3.4% | +2.1% |
| clearly better | +10.8% | +6.1% |
| almost the same | +6.8% | +0.8% |

So use it to pick the ranker, and an A/B test to learn what the change is worth.

**It notices an unfair page, but not every faulty log.** Here two equally good rankers were compared with 1,000 users, and one thing was broken:

| What is broken | Names a winner | Blocked |
|---|---|---|
| The page puts one ranker first in 55% of pairs | 27% | always |
| The same in 60% of pairs | 80% | always |
| 10% of one ranker's shown items are not logged | 100% | always |
| **10% of the clicks on one ranker's items are lost** | 100% | **never** |
| **Clicks on items both agree on are credited to one ranker** | 100% | **never** |
| 10% of all clicks are lost | 5% | never |
| Users who clicked nothing are not logged | 5% | never |

The check of `first_picks` sees which ranker was placed first. It cannot see clicks that are lost or credited to the wrong side. [Comparing the present ranker with itself](#check-the-setup-first) can: a fault like those two then names a winner where there is none.

False winners, intervals and faults are from 2,000 experiments a case. The users needed are computed from the simulated users' spread; for interleaving the experiments agreed within 15%. The lifts are those of all 200,000 simulated users of a case. All ran in December 2026 with [this script](https://github.com/kylejcaron/increment/blob/59dda059f2f35ba5efbc620538f6a8e43e22e7be/scripts/simulate_interleaving.py). The [method note](https://github.com/kylejcaron/increment/blob/main/docs/development/methods/interleaving.md#simulations) has every case.

## What it does not do yet

These are refused, before any data is read where the call alone shows it.

| You ask for | Do this instead |
|---|---|
| `by=`, `segment_correction=`, `segment_fdr=` | read all users; for one group, filter the table and give that group's `first_picks` |
| `exposed=`, `date=`, `trend=` | leave it out, and add each user's days up first |
| `sequential=` | fix the length beforehand and read once, at the end |
| `incr.ratio` | `incr.mean` of the numerator, if it is a count |
| `incr.retention`, `incr.quantile`, `incr.custom`, `incr.long_term` | `incr.mean` of a count or `incr.conversion` of a yes or no |
| `covariate=`, `covariate_missing=`, `prior=`, `days=`, `method=` | the metric without it |
| `margin_lift=`, `margin_diff=`, so also `role="guardrail"` | an ordinary experiment for what must not get worse |
| `missing="skip"` | `missing="zero"` or `missing="refuse"` |
| three or more rankers | merge and compare two at a time, each pair in lists of its own |
| `incr.Exposures`, or saved totals (`incr.Summary`) | a table with one row per user and ranker |

Several groups read one by one are not corrected for reading several.

A mean of values that are not whole numbers, such as amounts with cents, gets no numbers: its row reads `not_a_count`. Do not turn dollars into cents to get past the check, as a few large amounts can make a difference look sure. Compare a yes or no such as "bought".
