import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import tempfile
    from pathlib import Path

    import altair as alt
    import ibis
    import marimo as mo
    import polars as pl
    from realistic_demo.generate import generate

    import increment as incr

    return Path, alt, generate, ibis, incr, mo, pl, tempfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Analyze an experiment where the data is: in the warehouse

    A shop tested a one-page checkout against its old one. Its warehouse has a table
    of who saw which checkout, and tables of what shoppers did afterwards. You say
    which table is which and what to measure; `incr` sends one query, and only totals
    come back.

    DuckDB plays the warehouse here. The tables are [Ibis](https://ibis-project.org)
    tables, so for PostgreSQL only the connection is another.
    """)
    return


@app.cell
def _(Path, generate, ibis, tempfile):
    # Simulated: four tables as Parquet files. Yours are already there.
    folder = Path(tempfile.mkdtemp())
    generate(folder, partitions=2, users_per_partition=2000, seed=42)

    con = ibis.duckdb.connect()
    for _name in ("dim_user", "fact_assignment", "fact_exposure", "fact_orders", "events"):
        con.read_parquet(folder / _name / "**/*.parquet", table_name=_name)
    return (con,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The tables

    **Who saw which checkout, and when.** One row per shopper, with the country to
    split by later:
    """)
    return


@app.cell
def _(con):
    assigned = con.table("fact_assignment").filter(lambda t: t.experiment_id == "checkout_redesign")
    seen = (
        con.table("fact_exposure")
        .join(assigned, ["user_id", "experiment_id"])
        .join(con.table("dim_user"), "user_id")
        .select("user_id", "variant", "country", "exposed_at")
    )
    seen.order_by("exposed_at").head(3).to_polars()
    return (seen,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What shoppers did.** One row per event, each with a time. Refunded orders are
    filtered out before they are counted:
    """)
    return


@app.cell
def _(con, incr):
    completed = con.table("fact_orders").filter(lambda t: t.status == "completed")
    web = con.table("events")

    orders = incr.measure.Events(completed, time="ordered_at")
    visits = incr.measure.Events(web.filter(web.event_name == "page_view"), time="event_ts")
    loads = incr.measure.Events(
        web.filter(web.event_name == "page_load", web.page == "/checkout"), time="event_ts"
    )
    completed.select("order_id", "user_id", "ordered_at", "total_amount").head(3).to_polars()
    return loads, orders, visits


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## From events to one value per shopper

    Each measure turns events into one number per shopper. `days=14` counts the day
    the shopper first saw the checkout and the 13 after it, so everybody gets the same
    time, whenever they came. `band=(7, 14)` asks whether they came back on any of
    days 7 to 13.
    """)
    return


@app.cell
def _(incr, loads, orders, seen, visits):
    shoppers = incr.Exposures(
        seen,
        unit="user_id",
        arm="variant",
        exposed="exposed_at",
        start="2025-01-15",  # shoppers who came on these days
        end="2025-01-21",
        observed_through="2025-02-14",  # the last day the events are complete
        measures={
            "ordered": incr.measure.occurred(orders, days=14),
            "revenue": incr.measure.total(orders, "total_amount", days=14),
            "orders": incr.measure.count(orders, days=14),
            "came_back": incr.measure.occurred(visits, band=(7, 14)),
            "load_ms": incr.measure.total(loads, "load_time_ms", days=14),
            "loads": incr.measure.count(loads, days=14),
        },
    )
    return (shoppers,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What has to be true to ship it

    Write this down before the test starts.

    - The **primary** metric has to improve: more shoppers place an order.
    - A **guardrail** must not get worse by more than its margin: at most 2% fewer
      shoppers come back, and the page loads at most 5% slower.
    - A **secondary** metric informs and decides nothing.
    """)
    return


@app.cell
def _(incr):
    plan = incr.Spec(
        control="control",
        design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
        metrics=[
            incr.conversion("ordered", role="primary", better="higher"),
            incr.conversion("came_back", role="guardrail", better="higher", margin_lift=0.02),
            incr.ratio(
                "load_ms",
                "loads",
                name="load_time",
                role="guardrail",
                better="lower",
                margin_lift=0.05,
            ),
            incr.mean("revenue", role="secondary", better="higher"),
            incr.ratio("revenue", "orders", name="order_value", role="secondary", better="higher"),
        ],
    )
    return (plan,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Is the data in order?

    Look before you read any outcome. `consistent` means that nothing is shown to be
    wrong: the arms have the sizes that were planned, and nobody is in both.
    """)
    return


@app.cell
def _(incr, plan, shoppers):
    incr.health.check(shoppers, plan)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The result
    """)
    return


@app.cell
def _(incr, plan, shoppers):
    result = incr.analyze(shoppers, plan)
    result
    return (result,)


@app.cell(hide_code=True)
def _(mo, result):
    _ordered = result.row(metric="ordered")
    _back = result.row(metric="came_back")
    _load = result.row(metric="load_time")
    mo.md(f"""
    - **More shoppers order:** {_ordered.control:.1%} with the old checkout and
      {_ordered.treatment:.1%} with the new one, a lift of {_ordered.lift:.0%}. The
      interval says how sure that is: any lift from {_ordered.lift_lower:.0%} to
      {_ordered.lift_upper:.0%} fits the data.
    - **Loading is not much slower, if at all:** `no_worse` means that a slowdown of 5%
      is ruled out; the data allows at most {_load.lift_upper:.1%}.
    - **Coming back is open.** The estimate is a small gain, but a loss of up to
      {-_back.lift_lower:.1%} still fits the data, more than the 2% allowed.

    So the decision is `{result.decision.verdict}`. It does not say that the new
    checkout does harm. It says that one thing you asked for has not been shown.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **How many shoppers would settle it?** Without `lift=`, a guardrail is sized for the
    case that nothing changes. Start from the share that came back in this test:
    """)
    return


@app.cell
def _(incr, plan, result):
    came_back = incr.Baseline.conversion(result.row(metric="came_back").control)
    size = incr.sample_size(came_back, plan, metric="came_back")
    size
    return (size,)


@app.cell(hide_code=True)
def _(mo, result, size):
    _row = result.row(metric="came_back")
    _had = _row.n_control + _row.n_treatment
    mo.md(f"""
    About {size.n_total:,} shoppers, {size.n_total / _had:.0f} times the {_had:,} of this
    test. A margin of 2% is a strict one; settle it with the size in mind.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## One query, several views

    `summarize` keeps the totals, also by country. What follows reads them and does not
    go back to the warehouse. The totals can be saved: a small file without a single
    shopper in it.
    """)
    return


@app.cell
def _(Path, incr, plan, shoppers, tempfile):
    totals = Path(tempfile.mkdtemp()) / "checkout.summary"
    incr.summarize(shoppers, plan, by=["country"]).save(totals)

    by_country = incr.analyze(
        incr.load(totals),
        control="control",
        by="country",
        metrics=[incr.conversion("ordered", better="higher")],
    )
    by_country
    return (by_country,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Only one country reads `better`. That does not show that the countries differ; ask
    for the difference itself:
    """)
    return


@app.cell
def _(by_country, incr):
    differs = incr.heterogeneity.test(by_country)
    differs.to_frame().filter(scale="lift")[["metric", "segments", "finding", "p_value"]]
    return (differs,)


@app.cell(hide_code=True)
def _(differs, mo):
    _p = differs.to_frame().filter(scale="lift")["p_value"][0]
    mo.md(f"""
    The test says that they differ (p = {_p:.2f}). Here we know better: the simulation
    gives every country the same effect, so this is a false alarm. At this threshold one
    test in twenty raises one. Before you build something for one country, test it again
    there.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How it developed

    `trend="cumulative"` gives a row per day, each with everything up to that day. The
    rows read `monitoring`: they are for watching, not for stopping early.
    """)
    return


@app.cell
def _(alt, incr, pl, shoppers):
    watched = incr.analyze(
        shoppers, control="control", metrics=[incr.conversion("ordered")], trend="cumulative"
    ).to_frame()

    _base = alt.Chart(watched.filter(pl.col("date") >= pl.date(2025, 1, 22))).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d"))
    )
    _band = _base.mark_area(opacity=0.2).encode(
        y=alt.Y("effect_lower:Q", title="lift in shoppers who order", axis=alt.Axis(format="+%")),
        y2="effect_upper:Q",
    )
    _zero = alt.Chart().mark_rule(strokeDash=[4, 4]).encode(y=alt.datum(0))
    (_band + _base.mark_line().encode(y="effect:Q") + _zero).properties(width=640, height=260)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The band is the 95% interval; it narrows while shoppers and orders come in, and
    stands still once everyone's 14 days are over. The first week is left out, because
    its intervals are too wide to draw.

    ## The query

    `incr.warehouse.sql` returns it as text, without running it.
    """)
    return


@app.cell
def _(incr, mo, plan, shoppers):
    query = incr.warehouse.sql(shoppers, plan)
    mo.ui.code_editor(query, language="sql", disabled=True, max_height=260)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Next

    - The same experiment with its tables and metrics in YAML files, for a team that
      shares them: `data_model.py`.
    - The same result as one page for others to read: `dashboard.py`.
    """)
    return


if __name__ == "__main__":
    app.run()
