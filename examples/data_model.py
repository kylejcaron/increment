import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import shutil
    import tempfile
    from pathlib import Path
    from textwrap import dedent

    import ibis
    import marimo as mo
    import polars as pl
    from realistic_demo.generate import generate

    import increment as incr

    return Path, dedent, generate, ibis, incr, mo, pl, shutil, tempfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # How tables become metrics

    A team that runs many experiments does not want to say in each one what an order
    is. It says so once, in YAML files that everybody reviews and shares. Then an
    experiment is two lines of Python.

    This notebook follows one metric, the share of shoppers who order, from the raw
    tables to its row in the result.
    """)
    return


@app.cell
def _(Path, generate, ibis, incr):
    # Simulated Parquet files. The definitions name them from the repository's folder,
    # so start this notebook there.
    warehouse = Path("examples/realistic_demo/warehouse")
    generate(warehouse, partitions=2, users_per_partition=2000, seed=42)

    con = ibis.duckdb.connect()
    folder = Path("examples/realistic_demo/definitions")
    definitions = incr.warehouse.load(folder, con)
    return con, definitions, folder, warehouse


@app.cell
def _(definitions, incr):
    shoppers = definitions.exposures("checkout_redesign")
    plan = definitions.spec("checkout_redesign")

    result = incr.analyze(shoppers, plan)
    result
    return plan, result, shoppers


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The tables

    The raw tables belong to the shop, not to an experiment. A line joins two tables
    that share a column.
    """)
    return


@app.cell(hide_code=True)
def _(con, mo, warehouse):
    def _table(name):
        found = con.read_parquet(warehouse / name / "**/*.parquet", hive_partitioning=False)
        columns = "\n".join(
            f"    {str(kind).split('(')[0]} {column}" for column, kind in found.schema().items()
        )
        return f"  {name} {{\n{columns}\n  }}"

    mo.mermaid(
        "\n".join(
            [
                "erDiagram",
                "  dim_user ||--o{ snap_user_plan : user_id",
                "  dim_user ||--o{ fact_assignment : user_id",
                "  fact_assignment ||--o| fact_exposure : user_id",
                "  dim_user ||--o{ fact_orders : user_id",
                "  dim_user ||--o{ events : user_id",
                *(
                    _table(name)
                    for name in (
                        "dim_user",
                        "snap_user_plan",
                        "fact_assignment",
                        "fact_exposure",
                        "fact_orders",
                        "events",
                    )
                ),
            ]
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The files

    | File | It says |
    |:---|:---|
    | `fact_sources.yaml` | which rows are events, when they happened and whose they are |
    | `dim_sources.yaml` | what is known about a shopper, such as the country |
    | `exposures.yaml` | which event makes a shopper part of an experiment |
    | `metrics.yaml` | what to measure on each shopper |
    | `shop.metrics.yaml` | one metric in a format that a report can read as well |
    | `experiments.yaml` | what is compared, on which days, and which metric decides |

    Now the entries that our metric passes through, in order.
    """)
    return


@app.cell(hide_code=True)
def _(dedent, folder, mo):
    def entry(file, name):
        """One entry of a file, without its comments."""
        parts = (folder / file).read_text().replace("\n  - ", "\0  - ").split("\0")
        found = next(part for part in parts if f"name: {name}\n" in part)
        lines = (line for line in found.splitlines() if line.strip()[:1] not in ("", "#"))
        return mo.ui.code_editor(
            dedent("\n".join(lines)), language="yaml", disabled=True, show_copy_button=False
        )

    return (entry,)


@app.cell(hide_code=True)
def _(entry, mo):
    mo.vstack(
        [
            mo.md(r"""
    ### 1. An order is an event

    The query picks the rows: here completed orders, so a refunded one is no order in
    any experiment. `facts` gives the event a name and, if it has one, its value. `dims`
    names the tables that say more about the shopper; the join is made for you.
    """),
            entry("fact_sources.yaml", "orders"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(entry, mo):
    mo.vstack(
        [
            mo.md(r"""
    ### 2. A metric turns events into one number per shopper

    A `conversion` asks whether the event happened at all. The window of 14 days begins
    when the shopper first saw the checkout, so everybody gets the same time.
    """),
            entry("metrics.yaml", "conversion_rate"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(entry, mo):
    mo.vstack(
        [
            mo.md(r"""
    ### 3. An experiment says what is compared, and what decides

    The primary metric has to improve. A guardrail must not get worse by more than its
    margin. Secondary metrics inform.
    """),
            entry("experiments.yaml", "checkout_redesign"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `spec()` reads all this as the plan you could have written in Python, metric by
    metric:
    """)
    return


@app.cell
def _(mo, plan):
    mo.plain_text("\n".join(str(metric) for metric in plan.metrics))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Two shoppers

    Each of these two has two orders in the table. Which of them count?
    """)
    return


@app.cell
def _(con, pl, shoppers, warehouse):
    two = shoppers.units().filter(lambda t: t.user_id.isin([4, 32])).to_polars()
    raw = con.read_parquet(warehouse / "fact_orders/**/*.parquet").to_polars()

    (
        raw.join(two, on="user_id")
        .with_columns(day=(pl.col("ordered_at").dt.date() - pl.col("exposed_day")).dt.total_days())
        .with_columns(counts=(pl.col("status") == "completed") & pl.col("day").is_between(0, 13))
        .select("user_id", "exposed_day", "ordered_at", "day", "status", "total_amount", "counts")
        .sort("user_id", "ordered_at")
    )
    return (two,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `day` counts from the first look at the checkout, which is day 0. The first shopper
    has one order in time and one too late. The other has an order that was refunded, and
    one too late. So one of them converted:
    """)
    return


@app.cell
def _(two):
    two.select("user_id", "group_id", "conversion_rate", "revenue_per_user").sort("user_id")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Every shopper

    `units` does the same for all of them: one row each, with a column for every
    measure. The warehouse does the work, and you can save this table there.
    """)
    return


@app.cell
def _(plan, shoppers):
    rows = shoppers.units(plan, keep=["country", "plan"]).to_polars()
    rows.select(
        "user_id",
        "group_id",
        "exposed_day",
        "conversion_rate",
        "revenue_per_user",
        "country",
        "plan",
    ).sort("user_id").head(5)
    return (rows,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Every arm

    The average of that column in each arm is what the result shows as `control` and
    `treatment`:
    """)
    return


@app.cell
def _(pl, rows):
    rows.group_by("group_id").agg(
        shoppers=pl.len(), conversion_rate=pl.col("conversion_rate").mean()
    ).sort("group_id")
    return


@app.cell(hide_code=True)
def _(mo, result):
    _row = result.row(metric="conversion_rate")
    mo.md(f"""
    In the result: {_row.control:.4f} and {_row.treatment:.4f}, a lift of
    {_row.lift:.1%}. `incr.analyze` never fetched the rows for it. It asked the
    warehouse for the counts and sums of each arm.

    ## What was known before

    To split a result, use what a shopper was *before* seeing the checkout. A country
    never changes (`as_of: static`). A plan does, so its table has a row for each plan
    with the time it began, and `as_of: pre_exposure` takes the one that held then.
    """)
    return


@app.cell
def _(con, pl, rows, warehouse):
    _plans = con.read_parquet(warehouse / "snap_user_plan/**/*.parquet").to_polars()
    _latest = _plans.sort("valid_from").group_by("user_id").agg(plan_today=pl.last("plan"))

    rows.join(_latest, on="user_id").group_by("plan", "plan_today").len("shoppers").sort(
        "plan_today"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Many shoppers took the paid plan after the test. Split by today's plan, they would
    be a group that the new checkout itself may have made. Split by the plan before,
    nobody was in it yet.

    ## A mistake is found when the files are read

    Here somebody writes `ordr` for `order`. The message names the file and the place.
    """)
    return


@app.cell
def _(Path, con, folder, incr, mo, shutil, tempfile):
    broken = Path(tempfile.mkdtemp()) / "definitions"
    shutil.copytree(folder, broken)
    _file = broken / "metrics.yaml"
    _file.write_text(_file.read_text().replace("fact: order\n", "fact: ordr\n", 1))

    try:
        incr.warehouse.load(broken, con)
    except incr.InvalidDefinition as mistake:
        refused = mistake
    mo.plain_text(str(refused))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Next

    - The same experiment without files, with its tables and measures written in Python:
      `analysis_from_a_warehouse.py`.
    - Both experiments of these files on one page each: `dashboard.py`.
    """)
    return


if __name__ == "__main__":
    app.run()
