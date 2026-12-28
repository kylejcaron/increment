import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    import increment as incr

    return alt, incr, mo, np, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # CUPAC: let a model write the covariate

    A covariate is something you knew about a user before the test that predicts the
    metric. It takes noise out of the answer (see `cuped.py`). If you know many things about
    a user, a model can turn them into one number: its **prediction** of the metric. That
    number is then the covariate. This is called CUPAC.

    The steps:

    1. Train a model on *past* users.
    2. Predict the metric for the users of the test, from what was known *before* they entered.
    3. Pass the prediction as `covariate=`.

    ## Train on the past

    We made up a shop where revenue depends on two things known beforehand, `visits` and
    `tenure`, both shown as distances from the average. Revenue bends with visits: it does
    not follow a straight line. The model here is a small regression with a squared term.
    Any model will do.
    """)
    return


@app.cell
def _(np):
    rng = np.random.default_rng(3)

    def true_revenue(visits, tenure):
        return 20 + 3 * visits + 2 * tenure + 1.5 * (visits**2 - 1)

    def features(visits, tenure):
        return np.column_stack([np.ones_like(visits), visits, tenure, visits**2])

    past_visits, past_tenure = rng.normal(size=(2, 5_000))
    past_revenue = true_revenue(past_visits, past_tenure) + rng.normal(0, 2, 5_000)
    weights, *_ = np.linalg.lstsq(features(past_visits, past_tenure), past_revenue)
    return features, rng, true_revenue, weights


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Predict for the users of the test

    3,000 new users, half of them treated. The treatment adds 0.60 to everyone's revenue of
    about 20, so the true lift is **3%**.
    """)
    return


@app.cell
def _(features, np, pl, rng, true_revenue, weights):
    n_users = 3_000
    visits, tenure = rng.normal(size=(2, n_users))
    treated = rng.random(n_users) < 0.5
    users = pl.DataFrame(
        {
            "variant": np.where(treated, "treatment", "control"),
            "visits": visits,
            "tenure": tenure,
            "prediction": features(visits, tenure) @ weights,
            "revenue": true_revenue(visits, tenure) + 0.60 * treated + rng.normal(0, 2, n_users),
            "shoe_size": rng.normal(42, 2, n_users),
        }
    )
    users.head().with_columns(pl.selectors.float().round(2))
    return treated, users


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Does the prediction help?

    Four rows for the same question: no covariate, a useless one, the two raw columns, and
    the prediction.
    """)
    return


@app.cell
def _(incr, users):
    people = incr.Spec(arm="variant", control="control")
    result = incr.analyze(
        users,
        people,
        metrics=[
            incr.mean("revenue", name="no covariate"),
            incr.mean("revenue", covariate="shoe_size", name="useless covariate"),
            incr.mean("revenue", covariate=["visits", "tenure"], name="raw columns"),
            incr.mean("revenue", covariate="prediction", name="prediction"),
        ],
    )
    result
    return people, result


@app.cell(hide_code=True)
def _(alt, result):
    _base = alt.Chart(result.to_frame()).encode(y=alt.Y("metric:N", sort=None, title=None))
    alt.layer(
        alt.Chart().mark_rule(color="crimson", strokeDash=[4, 4]).encode(x=alt.datum(0.03)),
        _base.mark_rule(strokeWidth=3).encode(
            x=alt.X("effect_lower:Q", title="Lift over control", axis=alt.Axis(format="+.1%")),
            x2="effect_upper:Q",
        ),
        _base.mark_point(filled=True, size=80, opacity=1).encode(x="effect:Q"),
    ).properties(width=480, height=130, title="Red line: the true lift")
    return


@app.cell(hide_code=True)
def _(mo, result):
    _width = {row.metric: row.lift_upper - row.lift_lower for row in result.rows}
    _narrower = {name: 1 - width / _width["no covariate"] for name, width in _width.items()}
    mo.md(f"""
    - The raw columns make the interval {_narrower["raw columns"]:.0%} narrower.
    - The prediction makes it **{_narrower["prediction"]:.0%}** narrower. A covariate is
      used as a straight line, and the model has already done the bending.
    - The useless covariate changes next to nothing. A bad model costs you the gain, not
      the answer.

    The prediction does not have to be right in dollars. It only has to rise and fall with
    revenue.

    ## What can go wrong: a prediction that saw the test

    The model must not see anything the treatment can change. Say it also reads clicks
    from the first day *of the test*. Treated users click more, so their predictions
    rise with the effect:
    """)
    return


@app.cell
def _(incr, people, pl, treated, users):
    leaky = users.with_columns(prediction=pl.col("prediction") + 0.60 * pl.Series(treated))
    leaked = incr.analyze(leaky, people, metrics=[incr.mean("revenue", covariate="prediction")])
    leaked
    return (leaked,)


@app.cell(hide_code=True)
def _(leaked, mo):
    mo.md(f"""
    The covariate has taken the effect out together with the noise: {leaked.row().lift:+.1%}
    is left of the 3%. The note under the table warns you, because a column from before the
    test should look the same in both arms. A small leak can stay below that alarm, so
    check the dates of what the model reads.

    ## What can go wrong: missing predictions

    Scoring jobs fail. Here the treated users with high predictions have none:
    """)
    return


@app.cell
def _(incr, mo, people, pl, users):
    lost = (pl.col("variant") == "treatment") & (pl.col("prediction") > 24)
    gaps = users.with_columns(prediction=pl.when(~lost).then("prediction"))
    try:
        incr.analyze(gaps, people, metrics=[incr.mean("revenue", covariate="prediction")])
    except incr.IncrementError as error:
        refusal = str(error)
    mo.plain_text(refusal)
    return (gaps,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `incr` does not guess. You have to say what a gap means. Watch what the two ways of
    filling do when the gaps are *not* random:
    """)
    return


@app.cell
def _(gaps, incr, people):
    filled = incr.analyze(
        gaps,
        people,
        metrics=[
            incr.mean("revenue", name="no covariate"),
            incr.mean("revenue", covariate="prediction", covariate_missing="mean", name="mean"),
            incr.mean(
                "revenue", covariate="prediction", covariate_missing="indicator", name="indicator"
            ),
        ],
    )
    filled
    return (filled,)


@app.cell(hide_code=True)
def _(filled, mo):
    _lift = {row.metric: row.lift for row in filled.rows}
    mo.md(f"""
    Filling with the average reports {_lift["mean"]:+.1%} where the truth is +3%: the best
    treated customers now look like average ones who spent a lot. `"indicator"` also
    takes into account who had a gap, and lands at {_lift["indicator"]:+.1%}. That is the safer
    way, and the notes say so. But gaps in one arm alone mean that something broke: repair
    the scores, or use the row without a covariate.

    ## Before you rely on it

    - Train on users and dates from before the test.
    - Score both arms with the same model, the same code and the same day's data.
    - Decide beforehand that the adjusted row is the one that counts.
    """)
    return


if __name__ == "__main__":
    app.run()
