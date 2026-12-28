import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import ibis
    import marimo as mo
    import polars as pl
    from _seed import seed_event_log

    import increment as incr

    return alt, ibis, incr, mo, pl, seed_event_log


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # CUPED: a sharper answer from what you knew before

    Heavy users stay heavy users, whichever arm they land in. That makes a metric noisy,
    and the noise hides the effect. If you know how active each user was *before* the
    test, you can take that part out. The method is called CUPED, and the column from
    before is the **covariate**.

    How much it helps depends on how well the past predicts the metric. Here it helps one
    metric a lot and another hardly at all.

    ## The data

    4,000 users saw an old or a new onboarding flow, and one table of events holds what they
    did. The data is made up, and what a user did before and after is linked on purpose.

    - `seconds` is the time spent in the first 7 days, `purchased` is whether the user
      bought within 14 days.
    - Each has a partner from the 14 days before the user entered (`pre_days=14`).
    """)
    return


@app.cell
def _(ibis, incr, seed_event_log):
    con = ibis.duckdb.connect()
    seed_event_log(con, with_pre_period=True)
    log = con.table("event_log", database="analytics")

    events = incr.measure.Events(log, time="event_at")
    session, purchase = log.event == "session_end", log.event == "purchase"
    data = incr.Exposures(
        log.filter(log.experiment_id == "new_onboarding_v2"),
        unit="user_id",
        arm="group_id",
        exposed="event_at",
        start="2025-01-15",
        end="2025-01-31",
        observed_through="2025-02-13",
        measures={
            "seconds": incr.measure.total(events, "duration_s", days=7, where=session),
            "seconds_before": incr.measure.total(events, "duration_s", pre_days=14, where=session),
            "purchased": incr.measure.occurred(events, days=14, where=purchase),
            "purchases_before": incr.measure.count(events, pre_days=14, where=purchase),
        },
    )
    return (data,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## With and without the covariate

    Each metric is asked for twice, the second time with `covariate=`.
    """)
    return


@app.cell
def _(data, incr):
    plan = incr.Spec(
        control="control",
        metrics=[
            incr.mean("seconds"),
            incr.mean("seconds", covariate="seconds_before", name="seconds_adjusted"),
            incr.conversion("purchased"),
            incr.conversion("purchased", covariate="purchases_before", name="purchased_adjusted"),
        ],
    )
    result = incr.analyze(data, plan)
    result
    return plan, result


@app.cell(hide_code=True)
def _(alt, result):
    _base = alt.Chart(result.to_frame()).encode(y=alt.Y("metric:N", sort=None, title=None))
    alt.layer(
        _base.mark_rule(strokeWidth=3).encode(
            x=alt.X("effect_lower:Q", title="Lift over control", axis=alt.Axis(format="+.0%")),
            x2="effect_upper:Q",
        ),
        _base.mark_point(filled=True, size=80, opacity=1).encode(x="effect:Q"),
    ).properties(width=480, height=130)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The averages of the arms stay as they are. What changes is the effect and its interval:
    much narrower for `seconds`, about the same for `purchased`. The note says that a
    conversion with a covariate gets the usual test for large samples, where a plain one is
    tested exactly.

    ## Why it helps one metric and not the other

    The variance, a measure of noise, falls by about the **square of the correlation**
    between the metric and its partner. `data.units(plan)` gives the table with one row per
    user, so we can compare this rule (`expected_cut`) with what happened (`measured_cut`).
    """)
    return


@app.cell
def _(data, pl, plan, result):
    users = data.units(plan).to_polars()
    error = {row.metric: row.diff_se for row in result.rows}
    pairs = {"seconds": "seconds_before", "purchased": "purchases_before"}
    gains = pl.DataFrame(
        {
            "metric": metric,
            "correlation": users.select(pl.corr(metric, before)).item(),
            "measured_cut": 1 - (error[f"{metric}_adjusted"] / error[metric]) ** 2,
        }
        for metric, before in pairs.items()
    ).with_columns(expected_cut=pl.col("correlation") ** 2)
    gains.with_columns(pl.selectors.float().round(3))
    return (gains,)


@app.cell(hide_code=True)
def _(gains, mo):
    _seconds, _purchased = gains["measured_cut"]
    mo.md(f"""
    - **Time spent:** {_seconds:.0%} of the variance is gone. Without the covariate you
      would need about {1 / (1 - _seconds):.1f} times as many users for an interval this narrow.
    - **Purchases:** {_purchased:.0%}. A single yes or no is hard to predict.

    ## Rules to keep

    - **Only columns from before.** If the treatment can change the covariate, part of the
      effect is taken out with the noise.
    - **Choose first.** Say before the test which row counts. Picking the better one of two
      afterwards is a second chance at a false alarm.
    - **A weak covariate does little harm.** For several at once, or a model's prediction,
      see `cupac.py`.
    """)
    return


if __name__ == "__main__":
    app.run()
