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
    # You can offer it, not make them use it

    Every user of an app has a help button. Does clicking it raise what they spend? You
    cannot draw lots for who clicks. You can draw lots for who gets a **prompt** to click,
    and let everybody choose. That is enough to measure what a click is worth.

    The users are simulated, so the answer is known: a click adds **4** to a user's revenue. 12% click
    without a prompt, and they are big spenders who bring 8 more than others in any case.
    Another 43% click only when prompted.
    """)
    return


@app.cell(hide_code=True)
def _(np, pl):
    WORTH = 4.0  # what a click adds

    def simulate(seed, per_arm, needs_prompt=0.43):
        """One row per user: the prompt drawn by lot, the click chosen, the revenue."""
        rng = np.random.default_rng(seed)
        prompted = np.repeat([False, True], per_arm)
        kind = rng.random(2 * per_arm)
        eager = kind < 0.12
        clicked = eager | (prompted & (kind < 0.12 + needs_prompt))
        return pl.DataFrame(
            {
                "user_id": np.arange(2 * per_arm),
                "variant": np.where(prompted, "prompted", "control"),
                "clicked": clicked,
                "revenue": 20 + 8 * eager + WORTH * clicked + rng.normal(0, 6, 2 * per_arm),
            }
        )

    return WORTH, simulate


@app.cell
def _(simulate):
    users = simulate(seed=42, per_arm=1500)
    users.head(3)
    return (users,)


@app.cell(hide_code=True)
def _(mo, pl, users):
    _by_click = dict(users.group_by("clicked").agg(pl.col("revenue").mean()).iter_rows())
    naive = _by_click[True] - _by_click[False]
    mo.md(f"""
    ## The comparison that misleads

    Users who clicked spent {naive:.1f} more than users who did not. That is far more than
    the 4 a click is worth, because those who click by themselves spend more anyway.

    ## The comparison that works

    The prompt was drawn by lot, so the two arms hold the same kinds of people. `uptake`
    names the column of who clicked. `exclusion` is a reason in your own words, and it is
    kept with the result.
    """)
    return (naive,)


@app.cell
def _(incr, users):
    design = incr.Encouragement(
        uptake="clicked", exclusion="the prompt changes spending only through the click"
    )
    result = incr.analyze(
        users,
        arm="variant",
        control="control",
        unit="user_id",
        metrics=[incr.mean("revenue", better="higher")],
        design=design,
    )
    result
    return design, result


@app.cell(hide_code=True)
def _(mo, result):
    _uptake = result.row(estimand="uptake")
    _itt = result.row(estimand="itt")
    _late = result.row(estimand="late")
    mo.md(f"""
    Three questions, three rows. The column `estimand` says which effect it is.

    - **`uptake`: does the prompt make people click?** Yes: {_uptake.treatment:.0%} click
      with it and {_uptake.control:.0%} without.
    - **`itt`: what does the prompt do to revenue?** It adds {_itt.lift:.1%} over
      everyone who got it, whether they clicked or not. Read this row to decide about the
      prompt.
    - **`late`: what is a click worth?** {_late.effect:.1f}, and anything from
      {_late.effect_lower:.1f} to {_late.effect_upper:.1f} fits the data. It holds for
      those who click *because* of the prompt; the big spenders who click anyway, and those
      who never do, tell nothing about it.

    In short, `late` is the effect of the prompt on revenue, {_itt.diff:.2f}, divided by
    its effect on clicking, {_uptake.effect:.2f}.
    """)
    return


@app.cell(hide_code=True)
def _(WORTH, alt, mo, naive, pl, result):
    _late = result.row(estimand="late")
    _shown = pl.DataFrame(
        {
            "comparison": ["clickers minus the rest", "late, from the prompt"],
            "effect": [naive, _late.effect],
            "lower": [None, _late.effect_lower],
            "upper": [None, _late.effect_upper],
        }
    )
    _base = alt.Chart(_shown).encode(y=alt.Y("comparison:N", title=None, sort=None))
    _truth = alt.Chart().mark_rule(strokeDash=[4, 4]).encode(x=alt.datum(WORTH))
    mo.vstack(
        [
            (
                _base.mark_rule(strokeWidth=2).encode(x="lower:Q", x2="upper:Q")
                + _base.mark_point(filled=True, size=90).encode(
                    x=alt.X(
                        "effect:Q",
                        title="revenue added by a click",
                        scale=alt.Scale(domain=[0, 8]),
                    )
                )
                + _truth
            ).properties(width=520, height=90),
            mo.md("Dashed: the true worth of a click."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you have to believe

    The numbers cannot check either of these for you.

    - **The prompt works through the click alone.** If it also reminds people to buy,
      that gain is counted as if clicks had made it, and `late` is too large. Without a
      reason in `exclusion=` you get the first two rows and no `late`.
    - **The prompt puts nobody off.** Nobody who would have clicked stays away because of
      it.

    ## When the prompt hardly works

    Now 40 users in each arm, and a prompt that wins over only 4%:
    """)
    return


@app.cell
def _(design, incr, simulate):
    incr.analyze(
        simulate(seed=7, per_arm=40, needs_prompt=0.04),
        arm="variant",
        control="control",
        unit="user_id",
        metrics=[incr.mean("revenue", better="higher")],
        design=design,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `late` has no number: to divide by a change in clicking that may well be zero gives
    anything. The effect of the prompt itself, `itt`, stands as ever.

    ## Watch it while users come in

    Users meet the prompt on different days, and each gets 7 days to click and to spend.
    The table then has a row per user and day. `trend="completed"` counts a user once
    those 7 days are over, so that no one is judged halfway.
    """)
    return


@app.cell(hide_code=True)
def _(np, pl, simulate):
    _rng = np.random.default_rng(3)
    _users = simulate(seed=3, per_arm=1500)
    _count = len(_users)
    _users = _users.with_columns(
        entered=pl.date(2026, 3, 1) + pl.duration(days=pl.Series(_rng.permutation(_count) % 21)),
        click_after=pl.Series(_rng.integers(0, 7, _count)),
        spend_after=pl.Series(_rng.integers(0, 7, _count)),
    )
    # A row for each of a user's 8 days: the 7 that count, and one that shows they are over.
    days = _users.join(pl.DataFrame({"after": range(8)}), how="cross").select(
        "user_id",
        "variant",
        "entered",
        day=pl.col("entered") + pl.duration(days="after"),
        clicked=pl.col("clicked") & (pl.col("after") == pl.col("click_after")),
        revenue=pl.when(pl.col("after") == pl.col("spend_after")).then("revenue").otherwise(0.0),
    )
    return (days,)


@app.cell
def _(days, incr):
    watched = incr.analyze(
        days,
        arm="variant",
        control="control",
        unit="user_id",
        date="day",
        exposed="entered",
        metrics=[incr.mean("revenue", days=7, better="higher")],
        design=incr.Encouragement(
            uptake="clicked",
            uptake_days=7,
            exclusion="the prompt changes spending only through the click",
        ),
        trend="completed",
    ).to_frame()
    return (watched,)


@app.cell(hide_code=True)
def _(WORTH, alt, pl, watched):
    _late = watched.filter(pl.col("estimand") == "late", pl.col("effect").is_not_null())
    _base = alt.Chart(_late).encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d")))
    _truth = alt.Chart().mark_rule(strokeDash=[4, 4]).encode(y=alt.datum(WORTH))
    (
        _base.mark_area(opacity=0.2).encode(
            y=alt.Y("effect_lower:Q", title="revenue added by a click"), y2="effect_upper:Q"
        )
        + _base.mark_line().encode(y="effect:Q")
        + _truth
    ).properties(width=640, height=260)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The band is the 95% interval over all users whose 7 days are over by that day. It
    narrows as more users finish. These rows read `monitoring`: watch them, and decide
    when the planned number of users is in. Whoever looks every day and stops at a good
    one is often fooled.
    """)
    return


if __name__ == "__main__":
    app.run()
