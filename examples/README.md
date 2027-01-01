# Examples

Fifteen [marimo](https://marimo.io) notebooks. Each runs in seconds on made-up data
and needs no account, service or warehouse. Start with `analysis_from_a_dataframe.py`,
or with `analysis_from_a_warehouse.py` if your data is in one.

Run them from the folder of the repository:

```bash
uv run --extra demo marimo edit examples/analysis_from_a_dataframe.py
```

To read them with their results and run nothing, see the examples on [the website](https://getincrement.io/docs/examples/analysis_from_a_dataframe/).

**Did it work?**

- `analysis_from_a_dataframe.py`: from a table of users to what changed, how sure that is, and whether to ship.
- `analysis_from_a_warehouse.py`: the same where the tables are: name them, send one query, get totals back.
- `data_model.py`: keep tables, metrics and experiments in YAML files, and follow one metric through them.
- `breakout.py`: results by segment and by day, without fooling yourself.
- `dashboard.py`: one page about an experiment, to read or to send.

**Before the test, and sharper answers**

- `power.py`: how many users you need, and what you can find with those you have.
- `cuped.py`: use what you knew about users before the test to narrow the interval.
- `cupac.py`: let a model turn many such facts into one.
- `ttest_benchmark.py`: the numbers beside those of an ordinary t-test.

**When it is not a plain A/B test**

- `encouragement.py`: you can offer something but not make people use it; what is using it worth?
- `interleaving.py`: which of two rankers users choose from, with both in one list.
- `observational.py`: people chose for themselves; compare like with like, and see what that cannot fix.
- `hte.py`: whom it helps, and whom to treat.
- `overlapping_experiments.py`: two experiments on the same users, and whether they disturb each other.

**Many experiments together**

- `meta_analysis.py`: your win rate, the total programme effect corrected for the winner's curse, priors for the next experiment, and which kinds of change work best.

The folders: `realistic_demo/` makes the shop's tables and holds its definitions, and
`assignment/` shows how a web page and a server give each user an arm. `_seed.py` makes a table of events.
