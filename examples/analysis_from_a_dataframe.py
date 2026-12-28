import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd

    import increment as incr

    return alt, incr, mo, np, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Analyze an experiment from a dataframe

    You ran an experiment and have a table. `incr.analyze` tells you what changed
    and how sure you can be. Pandas, polars and pyarrow tables all work.

    ## The data

    A shop tested a new checkout page on 20,000 users for five days. We made the
    data up, so we know the truth: the new page makes **every order worth 15% more**,
    and does not change how many orders people place.

    `users` has one row per user. `pre_revenue` is what the user spent in the five
    days before the test.
    """)
    return


@app.cell(hide_code=True)
def simulate(np, pd):
    rng = np.random.default_rng(10)
    n_users, n_days = 20_000, 5

    # Keen shoppers visit more often, order more and spend more, before the test and during it.
    keen = rng.normal(size=n_users)
    treated = rng.random(n_users) < 0.5

    def shop(lift):
        visits = rng.random((n_days, n_users)) < np.clip(0.35 + 0.15 * keen, 0.05, 0.95)
        extra = rng.poisson(np.clip(0.4 + 0.2 * keen, 0.05, None), visits.shape)
        orders = np.where(visits, 1 + extra, 0)
        spend = rng.gamma(np.maximum(orders, 1), np.clip(10 + 4 * keen, 1, None))
        return orders, np.where(visits, spend * (1 + lift), 0)

    _, revenue_before = shop(lift=0)
    orders_by_day, revenue_by_day = shop(lift=0.15 * treated)

    daily = pd.DataFrame(
        {
            "user_id": np.tile(np.arange(n_users), n_days),
            "variant": np.tile(np.where(treated, "treatment", "control"), n_days),
            "entered": pd.Timestamp("2026-02-01"),
            "day": np.repeat(pd.date_range("2026-02-01", periods=n_days), n_users),
            "revenue": revenue_by_day.ravel(),
            "orders": orders_by_day.ravel(),
        }
    )
    users = daily.groupby(["user_id", "variant"], as_index=False)[["revenue", "orders"]].sum()
    users["purchased"] = users["orders"] > 0
    users["pre_revenue"] = revenue_before.sum(axis=0)
    users.head().round(2)
    return daily, users


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Did it work?

    Name the column that holds the arm, the arm to compare with, and the metrics:

    - `mean` is an average per user,
    - `conversion` is a share of users,
    - `ratio` is one total over another, here revenue per order.
    """)
    return


@app.cell
def _(incr, users):
    result = incr.analyze(
        users,
        arm="variant",
        control="control",
        unit="user_id",
        metrics=[
            incr.mean("revenue"),
            incr.ratio("revenue", "orders", name="order_value"),
            incr.mean("orders"),
            incr.conversion("purchased"),
        ],
    )
    result
    return (result,)


@app.cell(hide_code=True)
def _(mo, result):
    _revenue = result.row(metric="revenue")
    mo.md(f"""
    Read a row from left to right. Users in control spent {_revenue.control:.2f} on
    average, users in treatment {_revenue.treatment:.2f}. The `effect` is a `lift`, a
    change relative to control: **{_revenue.lift:+.1%}**. Every lift from
    {_revenue.lift_lower:+.1%} to {_revenue.lift_upper:+.1%} still fits the data.

    `p_value` says how often chance alone would give a difference at least this large if
    the page changed nothing. `finding` is the conclusion in one word. `higher` means that
    chance is a poor explanation. `inconclusive` means *not settled*. It does not mean
    "no effect".

    The four rows together tell the story:
    """)
    return


@app.cell(hide_code=True)
def _(alt, result):
    frame = result.to_frame()
    base = alt.Chart(frame).encode(y=alt.Y("metric:N", sort=None, title=None))
    alt.layer(
        alt.Chart().mark_rule(color="#999", strokeDash=[4, 4]).encode(x=alt.datum(0)),
        base.mark_rule(strokeWidth=2).encode(
            x=alt.X("effect_lower:Q", title="Lift over control", axis=alt.Axis(format="+.0%")),
            x2="effect_upper:Q",
        ),
        base.mark_point(filled=True, size=70, opacity=1).encode(
            x="effect:Q", tooltip=["metric", alt.Tooltip("effect:Q", format="+.1%"), "finding"]
        ),
    ).properties(width=520, height=130)
    return


@app.cell(hide_code=True)
def _(mo, result):
    _lift = {row.metric: row.lift for row in result.rows}
    mo.md(f"""
    Revenue rose because orders are worth more ({_lift["order_value"]:+.1%}), not because
    there are more of them ({_lift["orders"]:+.1%}, and its line crosses zero). Revenue per
    user is order value times orders per user, so the lifts multiply:
    {1 + _lift["order_value"]:.3f} × {1 + _lift["orders"]:.3f} =
    {(1 + _lift["order_value"]) * (1 + _lift["orders"]):.3f}.

    `result.to_frame()` gives the rows as a dataframe, which is what the chart is drawn from.

    ## Can the answer be sharper?

    People who spent a lot last week tend to spend a lot this week. That part of the
    spread has nothing to do with the new page, and `covariate=` takes it out. The method
    is known as CUPED. The column must be from *before* the test.
    """)
    return


@app.cell
def _(incr, users):
    sharper = incr.analyze(
        users,
        arm="variant",
        control="control",
        unit="user_id",
        metrics=[
            incr.mean("revenue"),
            incr.mean("revenue", covariate="pre_revenue", name="revenue_adjusted"),
        ],
    )
    sharper
    return (sharper,)


@app.cell(hide_code=True)
def _(mo, sharper):
    _plain, _adjusted = sharper.rows
    _width = (_adjusted.lift_upper - _adjusted.lift_lower) / (_plain.lift_upper - _plain.lift_lower)
    mo.md(f"""
    Same users, and the interval is **{1 - _width:.0%} narrower**. The estimate moves a
    little too, because the arms were not perfectly alike before the test. Decide before
    you look which of the two rows counts. `cuped.py` shows when this pays off.

    ## Can we ship it?

    Write down what has to be true, before the test starts:

    - The **primary** metric has to get better: revenue goes up.
    - The **guardrail** must not get clearly worse: the share of buyers may fall by 3% of
      its value at most. That limit is the margin.
    - Half of the users go to each arm. `incr` checks that they did, because lopsided arms
      are a sign of a broken assignment or lost data.
    """)
    return


@app.cell
def _(incr, users):
    plan = incr.Spec(
        arm="variant",
        control="control",
        unit="user_id",
        design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
        metrics=[
            incr.mean("revenue", covariate="pre_revenue", role="primary", better="higher"),
            incr.conversion("purchased", role="guardrail", better="higher", margin_lift=0.03),
        ],
    )
    decided = incr.analyze(users, plan)
    decided
    return (decided,)


@app.cell(hide_code=True)
def _(decided, mo):
    _guard = decided.row(metric="purchased")
    mo.md(f"""
    The verdict is **{decided.decision.verdict}**. Now that `incr` knows which way is good,
    a finding reads `better` instead of `higher`. The guardrail reads
    `{_guard.finding}`: its interval starts at {_guard.lift_lower:+.1%}, which is above the
    -3% we allowed. Only that end counts for a guardrail, and each end is wrong in at most
    5% of tests, which is why its `confidence` reads 0.9.

    Save the plan with `plan.save("plan.spec")` before the first user enters, and nobody
    has to argue afterwards about what was promised.

    ## What if I have a row per user and day?

    Then name two more columns: the day of the row (`date=`) and the day the user entered
    (`exposed=`). Now a metric can count a few days only.
    """)
    return


@app.cell(hide_code=True)
def _(daily):
    daily.head().round({"revenue": 2})
    return


@app.cell
def _(daily, incr):
    by_day = incr.analyze(
        daily,
        arm="variant",
        control="control",
        unit="user_id",
        date="day",
        exposed="entered",
        metrics=[
            incr.mean("revenue"),
            incr.mean("revenue", days=3, name="revenue_3_days"),
            incr.retention("orders", band=(1, 5), name="ordered_again"),
        ],
    )
    by_day
    return (by_day,)


@app.cell(hide_code=True)
def _(by_day, mo):
    _again = by_day.row(metric="ordered_again")
    mo.md(f"""
    - `revenue` is the same row as at the top: the days are added up for you.
    - `revenue_3_days` counts the day a user entered and the two days after it.
    - `ordered_again` is the share of users who ordered on any of days 1 to 4, where day 0
      is the day they entered: {_again.control:.1%} in control and {_again.treatment:.1%}
      in treatment.

    ## How likely is it that the new page is better?

    A p-value does not answer that. For an answer you have to say which lifts you thought
    likely before the test. This is called a prior. `Normal(0, 0.05)` says: most changes do
    little, and two in three stay within 5% either way.
    """)
    return


@app.cell
def _(incr, users):
    believed = incr.analyze(
        users,
        arm="variant",
        control="control",
        metrics=[incr.mean("revenue", better="higher", prior=incr.bayes.Normal(0, 0.05))],
    )
    posterior = incr.bayes.posterior(believed, metric="revenue")
    posterior
    return believed, posterior


@app.cell(hide_code=True)
def _(believed, mo, posterior):
    _row = believed.row(metric="revenue")
    mo.md(f"""
    We measured {_row.lift:+.1%}. Weighed against the prior, the best guess is
    {_row.posterior:+.1%}, because we said that lifts this large are rare. The chance that
    the new page is better at all rounds to {_row.chance_better:.0%}. The chance that it
    brings more than +10% is `posterior.above(0.10)`: **{posterior.above(0.10):.0%}**. The
    test itself does not change.

    ## Where to go next

    | Question | Notebook |
    |:--|:--|
    | How many users do I need? | `power.py` |
    | Does it work the same everywhere, and every day? | `breakout.py` |
    | When does a covariate help? | `cuped.py`, `cupac.py` |
    | Are these the numbers of a t-test? | `ttest_benchmark.py` |
    | My events are in a warehouse | `analysis_from_a_warehouse.py` |
    """)
    return


if __name__ == "__main__":
    app.run()
