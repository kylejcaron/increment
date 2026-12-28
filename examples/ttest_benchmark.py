import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl
    from scipy import stats

    import increment as incr

    return alt, incr, mo, np, pl, stats


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Are these the numbers of a t-test?

    Yes. For an average per user, `incr` gives the interval of Welch's t-test, the common
    test for two averages. Here you can check it against SciPy.

    ## One experiment

    400 users in each arm spend about 20 on average. We made the data up, and the treatment
    raises spending by 5%.
    """)
    return


@app.cell
def _(np, pl):
    def simulate(rng, n_per_arm, lift):
        spending = rng.normal(20, 8, (2, n_per_arm)).clip(0)
        control, treatment = spending[0], spending[1] * (1 + lift)
        table = pl.DataFrame(
            {
                "variant": np.repeat(["control", "treatment"], n_per_arm),
                "revenue": np.concatenate([control, treatment]),
            }
        )
        return control, treatment, table

    control, treatment, table = simulate(np.random.default_rng(5), n_per_arm=400, lift=0.05)
    return control, simulate, table, treatment


@app.cell
def _(incr, table):
    result = incr.analyze(table, arm="variant", control="control", metrics=[incr.mean("revenue")])
    result
    return (result,)


@app.cell
def _(control, stats, treatment):
    welch = stats.ttest_ind(treatment, control, equal_var=False)
    welch
    return (welch,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The same interval

    The t-test looks at the **difference** in money. The table above shows the **lift**, in
    percent. `incr` computes both, and the difference is one step away in `result.row()`:
    """)
    return


@app.cell
def _(control, pl, result, treatment, welch):
    row = result.row(metric="revenue")
    interval = welch.confidence_interval()
    side_by_side = pl.DataFrame(
        {
            "difference": ["estimate", "lower end", "upper end"],
            "incr": [row.diff, row.diff_lower, row.diff_upper],
            "SciPy": [treatment.mean() - control.mean(), interval.low, interval.high],
        }
    )
    side_by_side
    return row, side_by_side


@app.cell(hide_code=True)
def _(mo, row, side_by_side, welch):
    _gap = (side_by_side["incr"] - side_by_side["SciPy"]).abs().max()
    mo.md(f"""
    The largest gap between the two columns is {_gap:.0e}, which is rounding.

    ## Almost the same p-value

    `incr` reports p = {row.p_value:.5f}, and SciPy p = {welch.pvalue:.5f}. They differ a
    little because they test different things: `incr` tests the lift, the ratio of the
    averages, and SciPy tests their difference. The ratio is tested on the log scale. By
    hand:
    """)
    return


@app.cell
def _(control, np, pl, row, stats, treatment):
    # The squared relative error of each average, and Welch's degrees of freedom for their sum.
    errors = np.array(
        [arm.var(ddof=1) / arm.size / arm.mean() ** 2 for arm in (control, treatment)]
    )
    freedom = errors.sum() ** 2 / (errors**2 / (control.size - 1)).sum()
    log_ratio, error = np.log(treatment.mean() / control.mean()), np.sqrt(errors.sum())
    lower, upper = np.expm1(log_ratio + stats.t.ppf([0.025, 0.975], freedom) * error)

    by_hand = pl.DataFrame(
        {
            "lift": ["estimate", "lower end", "upper end", "p-value"],
            "incr": [row.lift, row.lift_lower, row.lift_upper, row.p_value],
            "by hand": [
                np.expm1(log_ratio),
                lower,
                upper,
                2 * stats.t.sf(abs(log_ratio) / error, freedom),
            ],
        }
    )
    by_hand
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Does the difference ever matter?

    Hardly. Here are 900 more experiments, all without any effect: 300 with 20 users per
    arm, 300 with 100, and 300 with 1,000. Each dot is one experiment, with SciPy's p-value
    across and that of `incr` upwards.
    """)
    return


@app.cell
def _(incr, np, pl, simulate, stats):
    def both(rng, n_per_arm):
        control, treatment, table = simulate(rng, n_per_arm, lift=0)
        found = incr.analyze(
            table, arm="variant", control="control", metrics=[incr.mean("revenue")]
        )
        return {
            "users per arm": n_per_arm,
            "incr": found.row().p_value,
            "SciPy": stats.ttest_ind(treatment, control, equal_var=False).pvalue,
        }

    many = np.random.default_rng(11)
    p_values = pl.DataFrame([both(many, n) for n in (20, 100, 1_000) for _ in range(300)])
    return (p_values,)


@app.cell(hide_code=True)
def _(alt, p_values):
    _axis = alt.Axis(values=[0, 0.5, 1])
    alt.Chart(p_values).mark_circle(size=14, opacity=0.6).encode(
        x=alt.X("SciPy:Q", title="p-value, SciPy", axis=_axis),
        y=alt.Y("incr:Q", title="p-value, incr", axis=_axis),
        column=alt.Column("users per arm:O", title="Users per arm"),
    ).properties(width=190, height=190)
    return


@app.cell
def _(p_values, pl):
    agreement = p_values.group_by("users per arm", maintain_order=True).agg(
        largest_gap=(pl.col("incr") - pl.col("SciPy")).abs().max().round(4),
        false_alarms_incr=(pl.col("incr") < 0.05).mean().round(3),
        false_alarms_scipy=(pl.col("SciPy") < 0.05).mean().round(3),
        same_conclusion=((pl.col("incr") < 0.05) == (pl.col("SciPy") < 0.05)).mean().round(3),
    )
    agreement
    return (agreement,)


@app.cell(hide_code=True)
def _(agreement, mo):
    _gaps = agreement["largest_gap"]
    mo.md(f"""
    With 20 users per arm the p-values are at most {_gaps[0]} apart, with 1,000 at most
    {_gaps[2]}. A false alarm is a p-value below 0.05 where nothing changed. It should
    happen in about 5% of experiments, and `same_conclusion` shows how often both tests
    agree on it.

    ## When the numbers do differ

    A **conversion** is a share of users. Where few users convert, `incr.conversion` uses an
    exact test, which is made for small counts and is no t-test. `incr.mean` on the same
    0/1 column stays with the t-test. Say 40 and 60 of 400 users bought something:
    """)
    return


@app.cell
def _(incr, np, pl):
    bought = pl.DataFrame(
        {
            "variant": np.repeat(["control", "treatment"], 400),
            "bought": np.repeat([1, 0, 1, 0], [40, 360, 60, 340]),
        }
    )
    incr.analyze(
        bought,
        arm="variant",
        control="control",
        metrics=[
            incr.mean("bought", name="as an average"),
            incr.conversion("bought", name="as a conversion"),
        ],
    )
    return


if __name__ == "__main__":
    app.run()
