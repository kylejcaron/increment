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
    # Whom does it help, and whom should we treat?

    An experiment says what a treatment does on average. Some users may gain more than
    others, and then it can pay to treat only those. The danger: a model *always* finds a
    best group, also where everybody gains the same. So the order is

    1. Did it work at all?
    2. How does the gain vary?
    3. Does the ranking hold on users the model never saw?
    4. Only then: whom to treat.

    The users are simulated, so the true gain of each one is known, in `true_gain`. The
    package never sees that column.
    """)
    return


@app.cell(hide_code=True)
def _(np, pl):
    def simulate(n, seed, varies):
        """One row per user. With `varies`, big spenders and iOS users gain more."""
        rng = np.random.default_rng(seed)
        spend = rng.lognormal(3.0, 0.35, n)  # in the 30 days before
        tenure = rng.gamma(2.0, 3.0, n)  # months
        platform = rng.choice(["ios", "android", "web"], n, p=[0.35, 0.45, 0.20])
        sessions = rng.poisson(8.0, n)
        big = (spend - spend.mean()) / spend.std()
        gain = 0.15 + varies * (0.10 * big + 0.08 * (platform == "ios"))
        treated = rng.random(n) < 0.5
        usual = 1 + 0.30 * big + 0.12 * np.minimum(tenure, 6) + 0.02 * sessions
        return pl.DataFrame(
            {
                "user_id": np.arange(n),
                "variant": np.where(treated, "treatment", "control"),
                "spend": spend,
                "tenure": tenure,
                "platform": platform,
                "sessions": sessions,
                "revenue": usual + gain * treated + rng.normal(0, 0.4, n),
                "true_gain": gain,
            }
        )

    return (simulate,)


@app.cell
def _(simulate):
    users = simulate(20_000, seed=20260812, varies=True)
    users.head(3)
    return (users,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Did it work at all?
    """)
    return


@app.cell
def _(incr, users):
    spec = incr.Spec(
        arm="variant",
        control="control",
        unit="user_id",
        metrics=[incr.mean("revenue", better="higher")],
    )
    result = incr.analyze(users, spec)
    result
    return result, spec


@app.cell(hide_code=True)
def _(mo, result, users):
    mo.md(f"""
    Yes: {result.row().diff:.2f} more revenue per user, or {result.row().lift:.0%}. The true
    average gain is {users["true_gain"].mean():.2f}.

    ## 2. How does the gain vary?

    `vary_by` names what may matter. Take only columns known before the experiment;
    something the treatment can change would fool the model.
    """)
    return


@app.cell
def _(incr, spec, users):
    traits = ["spend", "tenure", "platform", "sessions"]
    fit = incr.targeting.fit(users, spec, vary_by=traits)
    fit
    return fit, traits


@app.cell(hide_code=True)
def _(fit, mo):
    _high = fit.effect({"spend": 32, "tenure": 5, "platform": "ios", "sessions": 8})
    _low = fit.effect({"spend": 13, "tenure": 5, "platform": "android", "sessions": 8})
    mo.md(f"""
    Each row says how the gain changes with one column while the others stay the same. The
    interval of `spend` and that of iOS lie above zero; those of the others hold zero.
    That is how the users were made.

    `fit.effect({{"spend": 32, "platform": "ios", ...}})` gives the gain of one kind of user. An iOS user who spent 32 gains
    {_high.point:.2f} ({_high.lower:.2f} to {_high.upper:.2f}); an Android user who spent
    13 gains {_low.point:.2f} ({_low.lower:.2f} to {_low.upper:.2f}).

    ## 3. Does the ranking hold?

    `validate` fits the model on half of the users and ranks the other half by predicted
    gain. Then it measures what each fifth of them really gained.
    """)
    return


@app.cell
def _(incr, spec, traits, users):
    validation = incr.targeting.validate(users, spec, vary_by=traits)
    validation
    return (validation,)


@app.cell(hide_code=True)
def _(alt, validation):
    _base = alt.Chart(validation.to_frame()).encode(
        x=alt.X("group:N", title="group, by predicted gain", axis=alt.Axis(labelAngle=0))
    )
    _average = alt.Chart().mark_rule(strokeDash=[4, 4])
    (
        _base.mark_rule(strokeWidth=2).encode(
            y=alt.Y("effect_lower:Q", title="measured gain"), y2="effect_upper:Q"
        )
        + _base.mark_point(filled=True, size=90, opacity=1).encode(y="effect:Q")
        + _average.encode(y=alt.datum(validation.average.effect))
    ).properties(width=420, height=240)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The measured gain climbs from group 1 to group 5, so the ranking is `confirmed`. The
    dashed line is the average of all. The end of the print says who they are: group 5
    spends more and has more iOS users than group 1.

    ## The trap: a best group where there is none

    Now 1,200 users who all gain exactly 0.15. Take the fifth with the highest predicted
    gain, and measure it on the same users that made the prediction. Do that for 50 such
    experiments, and beside it what `validate` says.
    """)
    return


@app.cell
def _(incr, np, pl, simulate, spec, traits):
    _tries = []
    for _seed in range(50):
        _same = simulate(1200, seed=_seed, varies=False)
        _predicted = incr.targeting.fit(_same, spec, vary_by=traits).predict(_same)
        _best = _same.filter(pl.Series(_predicted > np.quantile(_predicted, 0.8)))
        _checked = incr.targeting.validate(_same, spec, vary_by=traits)
        _tries.append(
            {
                "on the same users": incr.analyze(_best, spec).row().diff,
                "on other users": _checked.groups[-1].effect,
                "confirmed": _checked.finding == "confirmed",
            }
        )
    tries = pl.DataFrame(_tries)
    tries.select(pl.exclude("confirmed").mean().round(3), pl.col("confirmed").sum())
    return (tries,)


@app.cell(hide_code=True)
def _(mo, tries):
    _same = tries["on the same users"].mean()
    mo.md(f"""
    Measured on the users that made it, the "best" group seems to gain {_same:.2f} on
    average, {_same / 0.15 - 1:.0%} more than the truth. Measured on others it gains
    {tries["on other users"].mean():.2f}, like everybody. And `validate` called the ranking
    `confirmed` in {tries["confirmed"].sum()} of the {len(tries)}; up to one in twenty is
    what its test allows.

    ## 4. Whom to treat

    Say we can treat 40% of our users. `rule` fits, checks and measures in one call. Settle
    the share before you see any result.
    """)
    return


@app.cell
def _(incr, spec, traits, users):
    rule = incr.targeting.rule(users, spec, vary_by=traits, fraction=0.4)
    rule
    return (rule,)


@app.cell
def _(pl, rule, users):
    chosen = rule.predict(users)  # true: treat this user
    users.group_by(treat=pl.Series(chosen)).agg(
        users=pl.len(), true_gain=pl.col("true_gain").mean().round(3)
    ).sort("treat")
    return


@app.cell(hide_code=True)
def _(mo, rule):
    mo.md(f"""
    The 40% gain {rule.treated.effect:.2f} each and the others {rule.others.effect:.2f};
    the true gains in the table agree. The others gain too, so if you can treat
    everybody, do.

    **When treating costs something,** give the cost and several shares. The best share is
    chosen on one half of the users and judged on the other. Here a treatment costs 0.15 a
    user:
    """)
    return


@app.cell
def _(incr, spec, traits, users):
    incr.targeting.rule(users, spec, vary_by=traits, fraction=[0.2, 0.4, 0.6, 0.8, 1.0], cost=0.15)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `net_benefit` in the last table is the gain less the cost, per user of the whole. The
    middle shares are nearly equal, and treating everybody is worth less.

    **And where nobody differs?** The rule says so, and refuses to pick:
    """)
    return


@app.cell
def _(incr, simulate, spec, traits):
    incr.targeting.rule(
        simulate(1200, seed=20260813, varies=False), spec, vary_by=traits, fraction=0.4
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `treat_alike`: decide by the row `everybody`. That a ranking is not confirmed does not
    prove that all gain the same. It takes many more users to see who gains more than to
    see that there is a gain.
    """)
    return


if __name__ == "__main__":
    app.run()
