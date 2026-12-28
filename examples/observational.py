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
    # When people chose for themselves

    A shop has a loyalty program. Members spend more than others. Is that the program, or
    the kind of people who join? Nobody drew lots, so a plain comparison cannot tell. What
    you can do is take out the differences you know of.

    The customers are simulated, so the answer is known: joining adds **4** to what a
    customer spends. Long-standing and frequent customers join more often, *and* spend
    more anyway.
    """)
    return


@app.cell(hide_code=True)
def _(np, pl):
    WORTH = 4.0  # what joining adds

    _rng = np.random.default_rng(42)
    _n = 3000
    _tenure = _rng.gamma(4, 6, _n)
    _visits = _rng.poisson(6, _n)
    _loyal, _frequent = (_tenure - 24) / 12, (_visits - 6) / 2.4
    _joined = _rng.random(_n) < 1 / (1 + np.exp(0.4 - 0.7 * _loyal - 0.4 * _frequent))
    customers = pl.DataFrame(
        {
            "user_id": np.arange(_n),
            "program": np.where(_joined, "joined", "not joined"),
            "tenure_months": _tenure,
            "visits_before": _visits,
            "spend": 40 + 6 * _loyal + 3 * _frequent + WORTH * _joined + _rng.normal(0, 8, _n),
        }
    )
    customers.group_by("program").agg(
        pl.len().alias("customers"), pl.exclude("user_id").mean().round(1)
    ).sort("program", descending=True)
    return WORTH, customers


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The two groups were different before anybody joined: look at the averages of
    `tenure_months` and `visits_before`.

    ## The plain difference
    """)
    return


@app.cell
def _(customers, incr):
    question = incr.Spec(
        arm="program",
        control="not joined",
        unit="user_id",
        metrics=[incr.mean("spend", better="higher")],
    )
    plain = incr.analyze(
        customers, question.replace(design=incr.Observational(method="unadjusted"))
    )
    plain
    return plain, question


@app.cell(hide_code=True)
def _(mo, plain):
    mo.md(f"""
    Members spend {plain.row().diff:.1f} more. The interval is narrow, and wrong: it says
    how much chance is in the number, and nothing about who joined.

    ## Compare like with like

    `adjust` names every column that explains both the choice and the spending, all known
    before the choice. The default method first asks how likely each customer was to join.
    Then it gives more weight to those whose choice was a surprise, until both groups look
    alike in these columns.
    """)
    return


@app.cell
def _(customers, incr, question):
    known = ["tenure_months", "visits_before"]
    weighted = incr.analyze(customers, question.replace(design=incr.Observational(adjust=known)))
    weighted
    return known, weighted


@app.cell(hide_code=True)
def _(mo, weighted):
    _row = weighted.row()
    mo.md(f"""
    Now `control` and `treatment` are the averages after the weighting, and they lie
    {_row.diff:.1f} apart ({_row.diff_lower:.1f} to {_row.diff_upper:.1f}). The first note
    is the price: this is the effect of joining *only if* these two columns explain every
    reason to join that also moves spending.

    ## Three ways to adjust, and one column too few

    `"iptw"` weights people, as above. `"aipw"` also predicts what each would have spent,
    and is right if either of its two models is. `"dml"` takes the predictable part out of
    both the choice and the spending, and compares what is left.

    The last line leaves `tenure_months` out, as if nobody had thought of it.
    """)
    return


@app.cell
def _(customers, incr, known, pl, plain, question, weighted):
    def adjusted(columns, method="iptw"):
        design = incr.Observational(adjust=columns, method=method)
        return incr.analyze(customers, question.replace(design=design))

    answers = {
        "not adjusted": plain,
        "iptw": weighted,
        "aipw": adjusted(known, "aipw"),
        "dml": adjusted(known, "dml"),
        "iptw without tenure": adjusted(["visits_before"]),
    }
    compared = pl.DataFrame(
        [
            {
                "method": name,
                "diff": answer.row().diff,
                "lower": answer.row().diff_lower,
                "upper": answer.row().diff_upper,
            }
            for name, answer in answers.items()
        ]
    )
    return (compared,)


@app.cell(hide_code=True)
def _(WORTH, alt, compared, mo):
    _base = alt.Chart(compared).encode(y=alt.Y("method:N", title=None, sort=None))
    _truth = alt.Chart().mark_rule(strokeDash=[4, 4]).encode(x=alt.datum(WORTH))
    mo.vstack(
        [
            (
                _base.mark_rule(strokeWidth=2).encode(x="lower:Q", x2="upper:Q")
                + _base.mark_point(filled=True, size=90, opacity=1).encode(
                    x=alt.X("diff:Q", title="spending added by joining", scale=alt.Scale(zero=True))
                )
                + _truth
            ).properties(width=560, height=170),
            mo.md("Dashed: the true worth of joining. Lines: 95% intervals."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(compared, mo):
    _by = {row["method"]: row for row in compared.iter_rows(named=True)}
    _with, _without = _by["iptw"]["diff"], _by["iptw without tenure"]["diff"]
    mo.md(f"""
    With both columns the three methods agree and hold the truth. Without tenure the answer
    is {_without:.1f}, about twice as large, and its interval looks just as sure of itself.
    No output can warn you of a column you do not have.

    What you can do is use a column you *do* have as a yardstick. Leaving out tenure moved
    the answer by {_without - _with:.1f}. So a cause that nobody recorded could explain all
    of the {_with:.1f} if it mattered as much as tenure does. If you can think of one, do
    not trust the number; draw lots.
    """)
    return


if __name__ == "__main__":
    app.run()
