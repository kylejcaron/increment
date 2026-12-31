# Two rankers in one list: interleaving

You have two rankers and want to know which one users choose from. Mix their results into one list, show it to every user, and count what each ranker's items earned. Each user is compared with themselves, so this needs far fewer users than an A/B test that gives each user one ranker. It names a winner, not [how much a rollout would change](../limitations.md#two-rankers-in-one-list).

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

**When a user clicks,** log the user, the request id and the item.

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
# A list that was logged twice would count its clicks twice.
shown = shown.unique(["user", "request", "item"])
clicked = pl.DataFrame(
    [("ann", 1, "b"), ("ann", 1, "c"), ("bob", 2, "a"), ("bob", 2, "e"), ("bob", 2, "b")],
    schema=["user", "request", "item"],
    orient="row",
)

per_item = clicked.group_by("user", "request", "item").len("clicks")
per_user = (
    shown.join(per_item, on=["user", "request", "item"], how="left")
    .filter(pl.col("ranker").is_not_null())
    .group_by("user", "ranker")
    .agg(pl.col("clicks").sum())
    .sort("user", "ranker")
)
first_picks = {"current": 0, "new": 0} | dict(
    shown.filter(pl.col("pair").is_not_null())
    .sort("position")
    .group_by("user", "request", "pair")
    .agg(pl.col("ranker").first())
    .group_by("ranker")
    .len()
    .sort("ranker")
    .iter_rows()
)
per_user
first_picks
```
```text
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
{'current': 1, 'new': 3}
```

The join starts from what was shown. Starting from the clicks would lose the users who clicked nothing, and make both means too high. The click on `c` counts for nobody, as `c` has no ranker.

`per_user` is the table for `incr.analyze`, and `first_picks` goes into `incr.Interleaved`.

## The table

One row per user and ranker, and one column per metric: what that ranker's items earned from that user.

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

Count, for each ranker, the pairs in which its item was placed first. Count them over every merged list you read, whether anyone clicked or not. Name the rankers as the `ranker` column does. If the page ended before the second item of a pair, the pair counts for the item that was shown. A user whose lists had no competing pair can be left out. [From your log to the table](#from-your-log-to-the-table) has the code.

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

## How it was checked

These runs use this release's code on simulated experiments whose true answer is known. [Simulated experiments](../validation.md#simulated-experiments) lists the other checks. The script that ran them is [in the repository](https://github.com/kylejcaron/increment/blob/2caf5898c8e05623b18bddfded44414ba5b00102/scripts/simulate_interleaving.py). Each size runs 2,000 experiments, with 100, 300, 1,000, 3,000 or 10,000 users. Clicks follow one of two models. In `place`, each position is looked at on its own chance. In `top`, users read down the page and stop after a click or by chance.

**Two rankers that are equally good.** A winner was named in 3.7% to 5.9% of experiments, against a bar of 7.5%. The 95% intervals held the truth in 94.2% to 96.2%, against a bar of 92.5%. At 100 users a plain A/B test does worse on the same rankers: it names a winner in 7.8% (`place`) and 7.5% (`top`) of experiments, at or above the bar, and its intervals hold the truth in 92.2% and 92.4%, below it.

**Two rankers that nearly agree.** In the "almost the same" world the rankers share about 9 of their top 10 items, averaged over each user's first three visits. The true lift measured by interleaving is 6.8% (`place`) and 7.5% (`top`). The A/B lift on the same rankers is 0.8% and 0.3%, as the two designs measure different things. At 1,000 users interleaving named the new ranker better in 53% (`place`) and 47% (`top`) of experiments, and at 10,000 users in every one. The A/B test named it in about 5% and about 3% at 10,000 users.

**How many users.** The planning formula and the simulated count agree within 15%. For 80% power with rankers that are slightly better (`place`), interleaving needs 3,312 users and an A/B test needs 156,339. An A/B test that adjusts for each user's clicks before the test, using 60,000 users from before, needs 15,137.

**Faults.** Each fault was put into equal rankers at 1,000 users, by `place`, and read by the verdict:

- A merge that puts the new ranker first in 55%, 60% or 80% of pairs is blocked in every run.
- Losing 10% of the new ranker's rows from the log is blocked in every run.
- Drawing one coin for a whole list, not one per pair, is blocked in only 3.4% of runs.
- Crediting clicks on items both rankers share to the new ranker names the new ranker in every run, and the check passes.
- Losing 10% of the new ranker's clicks names the current ranker in 99.9% of runs, and nothing blocks it.

The first-pick check guards the merge. It does not see a log that credits or drops clicks unevenly, so a clean merge does not protect against a log that is wrong in these ways.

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

`incr.sample_size`, `incr.power` and `incr.mde` do not size this design. To judge how many users you need, run your ranker against one you made worse on purpose. See how wide the interval is and how large the difference. If the interval at `n` users is ±`w` and you want ±`t`, you need about `n (w / t)²` users.
