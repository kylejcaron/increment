# Increment

[![CI](https://github.com/kylejcaron/increment/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kylejcaron/increment/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/increment?include_prereleases)](https://pypi.org/project/increment/)
[![Python](https://img.shields.io/pypi/pyversions/increment)](https://pypi.org/project/increment/)
[![License](https://img.shields.io/pypi/l/increment)](https://github.com/kylejcaron/increment/blob/main/LICENSE)

Increment is a Python library that tells you whether an A/B test worked: what changed, how sure you can be, and whether what you set out to show has been shown. Give it a dataframe or the tables in your warehouse, and it says plainly when the data cannot settle the question.

[Quickstart](https://getincrement.io/docs/guides/quickstart/) ·
[Guides](https://getincrement.io/docs/) ·
[Example notebooks](https://github.com/kylejcaron/increment/blob/main/examples/README.md) ·
[API](https://getincrement.io/docs/api/)

## Install

```bash
pip install increment polars
```

Python 3.12 or newer. Polars, pandas and PyArrow tables all work; the example uses Polars. DuckDB has no wheel for Python 3.15 yet, so take 3.12 to 3.14 for `increment[demo]`.

## Did it work?

One row per user: which version they saw, and what they did.

```python
import numpy as np
import polars as pl

import increment as incr

# Made-up data: the treatment makes 10% more users buy.
rng = np.random.default_rng(1)
n = 20_000
treated = rng.random(n) < 0.5
bought = rng.random(n) < np.where(treated, 0.33, 0.30)
users = pl.DataFrame(
    {
        "user_id": np.arange(n),
        "variant": np.where(treated, "treatment", "control"),
        "purchased": bought,
        "revenue": bought * rng.gamma(2, 20, n),
    }
)

result = incr.analyze(
    users,
    arm="variant",
    control="control",
    unit="user_id",
    metrics=[incr.mean("revenue"), incr.conversion("purchased")],
)
print(result)
```
```text
metric     arm        control  treatment  effect  effect_lower  effect_upper  p_value  finding
revenue    treatment  11.9869  13.0894    0.0920  0.0342        0.1530        0.00152  higher
purchased  treatment  0.2962   0.3281     0.1076  0.0628        0.1542        1.2e-06  higher
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

Revenue per user rose by 9%, and any lift from 3% to 15% fits the data. `finding` is the conclusion in one word; `inconclusive` would mean not settled, not "no effect". The [quickstart](https://getincrement.io/docs/guides/quickstart/) goes on from here to a decision to ship.

## In your warehouse

Say which table holds who saw what, and which holds the events. Increment sends one query that only reads, through [Ibis](https://ibis-project.org/), and for most metrics only totals come back.

```bash
pip install "increment[warehouse]" "ibis-framework[duckdb]" "duckdb<2"
```

For another warehouse take its backend in place of the last two, such as `"ibis-framework[postgres]"`. DuckDB 2 does not work with Ibis yet.

<details>
<summary>Two tables to try it on, in DuckDB</summary>

```python
import ibis

con = ibis.duckdb.connect()  # your own connection goes here
_ = con.raw_sql("""
CREATE TABLE exposures AS SELECT i AS user_id, TIMESTAMP '2025-03-03 09:00:00' AS seen_at,
  CASE WHEN i % 2 = 0 THEN 'control' ELSE 'treatment' END AS variant FROM range(4000) t(i);
CREATE TABLE orders AS SELECT i % 4000 AS user_id, 5.0 + i % 41 + i % 2 * 2 AS amount,
  TIMESTAMP '2025-03-03 10:00:00' + INTERVAL 1 HOUR * (i % 200) AS paid_at FROM range(9000) t(i);
""")
```

</details>

```python
orders = incr.measure.Events(con.table("orders"), time="paid_at")
exposures = incr.Exposures(
    con.table("exposures"),
    unit="user_id",
    arm="variant",
    exposed="seen_at",
    start="2025-03-03",
    end="2025-03-03",
    observed_through="2025-03-10",
    measures={"revenue": incr.measure.total(orders, "amount", days=7)},
)
print(incr.analyze(exposures, control="control", metrics=[incr.mean("revenue")]))
```
```text
metric   arm        control  treatment  effect  effect_lower  effect_upper  p_value   finding
revenue  treatment  44.3805  47.9295    0.0800  0.0397        0.1218        7.49e-05  higher
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

The queries are tested on DuckDB and PostgreSQL with every change, and on Snowflake and BigQuery before a release. Other warehouses that Ibis reaches are not tested.
Tables, metrics and experiments can also live in [YAML files](https://getincrement.io/docs/guides/warehouse/).

## What else it does

| Your question | Guide |
|---|---|
| How many users do I need, and how many days? | [Planning](https://getincrement.io/docs/guides/planning/) |
| Can I get a sharper answer from the same users? | [Covariates (CUPED)](https://getincrement.io/docs/guides/covariates/) |
| May I look before it ends? | [Looks](https://getincrement.io/docs/guides/looks/) |
| Can we ship it, without breaking anything else? | [Primaries and guardrails](https://getincrement.io/docs/guides/quickstart/) |
| Where does it work, and whom should we treat? | [Segments](https://getincrement.io/docs/guides/segments/), [targeting](https://getincrement.io/docs/guides/targeting/) |
| Is the data in order? | [Data checks](https://getincrement.io/docs/guides/health/) |
| What if it is no plain A/B test? | [Switchbacks](https://getincrement.io/docs/guides/switchbacks/), [encouragement](https://getincrement.io/docs/guides/encouragement/), [not randomized](https://getincrement.io/docs/guides/not-randomized/), [two rankers in one list](https://getincrement.io/docs/guides/interleaving/), [overlapping tests](https://getincrement.io/docs/guides/overlap/) |
| Which version does this user get? | [Assignment](https://getincrement.io/docs/guides/assignment/), the same in Python and JavaScript |

It does not host feature flags and does not collect events.

## Moving from 0.1

0.2 has new calls and does not open files saved by 0.1: [every old name with its new one](https://getincrement.io/docs/moving/), and [which numbers change](https://getincrement.io/docs/differences/).
To stay where you are, install `"increment<0.2"`.

## Status

Alpha: names, defaults and numbers can still change with a release, so pin the version you decide with. Read [what the methods cannot do](https://getincrement.io/docs/limitations/) before you rely on a result, and [how the results were checked](https://getincrement.io/docs/validation/).

## License

Apache 2.0: [LICENSE](https://github.com/kylejcaron/increment/blob/main/LICENSE) and [NOTICE](https://github.com/kylejcaron/increment/blob/main/NOTICE). To contribute, see [CONTRIBUTING.md](https://github.com/kylejcaron/increment/blob/main/CONTRIBUTING.md); it asks for a signed [Contributor License Agreement](https://github.com/kylejcaron/increment/blob/main/.github/CLA.md). Copyright 2026 Kyle Caron.
