# Increment

You ran an experiment. Increment tells you what changed, how sure you can be, and whether what you set out to show has been shown. It is a Python library: you give it a dataframe, or name the tables in your warehouse, and you get a small table to read.

```bash
pip install increment polars
```

```python
import increment as incr

incr.analyze(
    users,  # one row per user
    arm="variant",
    control="control",
    unit="user_id",
    metrics=[incr.mean("revenue"), incr.conversion("purchased")],
)
```

That shows what changed. To ask whether you can ship, say what has to be true on the metrics: `role="primary"` on what the change is for, and `role="guardrail"` with a margin on what must not get worse ([how](guides/quickstart.md#3-say-what-has-to-be-true-to-ship)). An estimate inside a limit does not show that the limit holds. The margin tests that.

**[Start with the quickstart](guides/quickstart.md):** five minutes from a table to a decision, with an example that runs as it stands. Python 3.12 or newer.

## What do you want to know?

| Before the test | |
|---|---|
| How many users do I need? | [Planning](guides/planning.md) |
| Which user gets which version? | [Assignment](guides/assignment.md) |

| While it runs | |
|---|---|
| Is the data in order? | [Data checks](guides/health.md) |
| May I look, and stop early? | [Looks](guides/looks.md) |

| When it is over | |
|---|---|
| Did it work, and can we ship it? | [Quickstart](guides/quickstart.md) |
| Can I get a sharper answer from the same users? | [Covariates (CUPED)](guides/covariates.md) |
| Where does it work better? | [Segments](guides/segments.md) |
| Whom should we treat? | [Targeting](guides/targeting.md) |
| What is it worth for the whole site? | [Sitewide](guides/sitewide.md) |
| Did a programme's past experiments pay off? | [Track record](guides/track-record.md) |

| When it is no plain A/B test | |
|---|---|
| Stores or cities take turns | [Switchbacks](guides/switchbacks.md) |
| We can offer it, not make people use it | [Encouragement](guides/encouragement.md) |
| Every user sees two rankers' results in one list | [Interleaving](guides/interleaving.md) |
| People chose for themselves | [Not randomized](guides/not-randomized.md) |
| Users are in two experiments at once | [Overlap](guides/overlap.md) |

Every question with its call, every option and every word in a result are on [the API page](api.md). `incr.explain(word)` says the same in Python.

## What to install

| Your data | Install |
|---|---|
| a dataframe: Polars, pandas or PyArrow | `increment` |
| a warehouse | `"increment[warehouse]"` and the Ibis backend for yours, such as `"ibis-framework[postgres]"` |
| DuckDB | `"increment[warehouse]" "ibis-framework[duckdb]" "duckdb<2"`: DuckDB 2 does not work with Ibis yet |
| a warehouse, with [metrics shared with other tools](guides/warehouse.md#metrics-shared-with-other-tools) | also `"increment[metric-definitions]"` |
| the dashboard, with `show`, `html` and `table` | `"increment[dashboard]"` |
| the [example notebooks](examples/analysis_from_a_dataframe.md), with DuckDB | `"increment[demo]"`, on Python 3.12 to 3.14: DuckDB has no wheel for 3.15 yet |

## Before you rely on it

Read [what the methods assume and cannot do](limitations.md), and [how the results were checked](validation.md). This is an alpha: names, defaults and numbers can still change with a release. If you know 0.1, read [moving from 0.1](moving.md) first.

Increment does not host feature flags and does not collect events.
