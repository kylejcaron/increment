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
    # Break a result down: by segment and by day

    The overall result says whether a change works. Then people ask: does it work in every
    country? On the phone too? Is the effect wearing off? This notebook answers these
    questions, and shows how not to fool yourself on the way.

    ## The data

    6,000 users got an old or a new onboarding flow. They joined over two weeks from
    15 January, and the data runs to 11 February. `daily` has one row per user and day with
    the minutes they spent. We made it up, so we know the truth:

    - The **country** makes no difference to the effect.
    - The **platform** does. On the web the new flow adds 12% for good, and in the app
      nothing that lasts.
    - Everyone is curious at first. That adds 30% on the first day and then fades quickly.
    """)
    return


@app.cell(hide_code=True)
def _(np, pl):
    rng = np.random.default_rng(4)
    n_users = 6_000
    users = pl.DataFrame(
        {
            "user_id": np.arange(n_users),
            "variant": np.where(rng.random(n_users) < 0.5, "new", "old"),
            "joined": np.datetime64("2025-01-15")
            + rng.integers(0, 14, n_users) * np.timedelta64(1, "D"),
            "country": rng.choice(["US", "GB", "DE", "CA"], n_users, p=[0.5, 0.2, 0.18, 0.12]),
            "platform": rng.choice(["web", "app"], n_users, p=[0.65, 0.35]),
            "habit": rng.gamma(2, 5, n_users),  # a user's usual minutes per day
        }
    )
    since = pl.col("since")
    lasting = pl.when(pl.col("platform") == "web").then(0.12).otherwise(0.0)
    lift = pl.when(pl.col("variant") == "new").then(lasting + 0.30 * 0.6**since).otherwise(0.0)
    daily = (
        users.join(pl.DataFrame({"since": np.arange(28)}), how="cross")
        .with_columns(
            day=pl.col("joined") + pl.duration(days=since), usual=pl.col("habit") * (1 + lift)
        )
        .filter(pl.col("day") <= pl.date(2025, 2, 11))
    )
    daily = daily.with_columns(minutes=rng.exponential(daily["usual"].to_numpy()))
    daily = daily.drop("habit", "since", "usual")
    daily.head().with_columns(pl.col("minutes").round(1))
    return (daily,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The overall result

    `days=14` counts each user's first 14 days, so that early and late joiners are measured
    alike.
    """)
    return


@app.cell
def _(daily, incr):
    onboarding = incr.Spec(
        arm="variant", control="old", unit="user_id", date="day", exposed="joined"
    )
    minutes = incr.mean("minutes", days=14, better="higher")
    incr.analyze(daily, onboarding, metrics=[minutes])
    return minutes, onboarding


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Does it work in every country?

    `by=` gives a row for each segment.
    """)
    return


@app.cell
def _(daily, incr, minutes, onboarding):
    by_country = incr.analyze(daily, onboarding, metrics=[minutes], by="country")
    by_country
    return (by_country,)


@app.cell(hide_code=True)
def _(by_country, mo):
    _open = [row.segment for row in by_country.rows if row.finding == "inconclusive"]
    _wide = by_country.row(segment="CA")
    mo.md(f"""
    It is tempting to read this as "it works everywhere but in {", ".join(_open)}". That is a
    mistake. Canada has the fewest users, so its interval is the widest: from
    {_wide.lift_lower:+.1%} to {_wide.lift_upper:+.1%}. It holds zero, and it also holds the
    lift of every other country.

    **One segment with a clear effect and another without does not make a difference between
    them.** Ask for the difference itself:
    """)
    return


@app.cell
def _(by_country, incr):
    incr.heterogeneity.test(by_country)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The first line is the answer: no sign that the effect differs. We know that this is
    right. In real life it means "not shown", because few or noisy segments can hide a
    difference.

    In the last table, `shrunk` is a better guess for each country. It pulls the noisy
    estimates toward the others.

    ## And on every platform?
    """)
    return


@app.cell
def _(daily, incr, minutes, onboarding):
    by_platform = incr.analyze(daily, onboarding, metrics=[minutes], by="platform")
    by_platform
    return (by_platform,)


@app.cell
def _(by_platform, incr):
    incr.heterogeneity.contrast(by_platform, "web", "app")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This time the difference is real, and the test finds it. `contrast` compares two
    segments that you named beforehand. `test` looks at all of them at once.

    Split only by what was known *before* the test. A split by "bought something or not"
    compares unlike people, because the change itself can move them from one group to the
    other.

    ## How does it develop over time?

    `trend="cumulative"` gives a row per calendar day, with everything up to that day.
    `trend="daily"` uses the data of that day alone.
    """)
    return


@app.cell
def _(daily, incr, onboarding, pl):
    spent = [incr.mean("minutes")]
    so_far = incr.analyze(daily, onboarding, metrics=spent, trend="cumulative").to_frame()
    each_day = incr.analyze(daily, onboarding, metrics=spent, trend="daily").to_frame()
    so_far.select(
        "date", pl.col("control", "treatment").round(1), pl.col("effect").round(3), "finding"
    ).tail(3)
    return each_day, so_far, spent


@app.cell(hide_code=True)
def _(alt):
    def lift_chart(frame, x, title, color=None):
        """The lift as a line, with its interval as a band and a dashed line at zero."""
        base = alt.Chart(frame).encode(x=x)
        if color:
            base = base.encode(color=color)
        band = base.mark_area(opacity=0.25).encode(
            y=alt.Y("effect_lower:Q", title="Lift over control", axis=alt.Axis(format="+.0%")),
            y2="effect_upper:Q",
        )
        zero = alt.Chart().mark_rule(color="#666", strokeDash=[4, 4]).encode(y=alt.datum(0))
        return (band + base.mark_line().encode(y="effect:Q") + zero).properties(
            width=300, height=200, title=title
        )

    return (lift_chart,)


@app.cell(hide_code=True)
def _(alt, each_day, lift_chart, so_far):
    _day = alt.X("date:T", title=None, axis=alt.Axis(format="%-d %b", tickCount=5))
    (
        lift_chart(so_far, _day, "Everything so far") | lift_chart(each_day, _day, "Each day alone")
    ).resolve_scale(y="shared")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The effect starts high and comes down. The single days are noisier, and they show the
    fading better, because the left chart still carries the good first days.

    Every one of these rows reads `monitoring`. They are for watching and conclude nothing:
    with a verdict every day, some day would look good by chance.

    To see the metric itself, draw the two averages instead of the lift:
    """)
    return


@app.cell
def _(alt, each_day):
    averages = each_day.unpivot(
        ["control", "treatment"], index="date", variable_name="average", value_name="minutes"
    )
    alt.Chart(averages).mark_line().encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%-d %b")),
        y=alt.Y("minutes:Q", title="Minutes per user and day", scale=alt.Scale(zero=False)),
        color=alt.Color("average:N", title="Average of"),
    ).properties(width=520, height=200)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `by=` and `trend=` work together:
    """)
    return


@app.cell
def _(alt, daily, incr, lift_chart, onboarding, spent):
    by_both = incr.analyze(daily, onboarding, metrics=spent, trend="cumulative", by="platform")
    lift_chart(
        by_both.to_frame(),
        alt.X("date:T", title=None, axis=alt.Axis(format="%-d %b")),
        "Everything so far, by platform",
        color=alt.Color("segment:N", title="Platform"),
    ).properties(width=520)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Is the effect wearing off?

    Calendar days mix people who joined yesterday with people who joined two weeks ago. To
    see whether the novelty fades, count from the day each user joined. Ask for one metric
    per window length: the first day, the first two days, and so on.
    """)
    return


@app.cell
def _(alt, daily, incr, lift_chart, onboarding, pl):
    windows = [incr.mean("minutes", days=days, name=str(days)) for days in range(1, 15)]
    since_joining = incr.analyze(daily, onboarding, metrics=windows).to_frame()
    since_joining = since_joining.with_columns(days=pl.col("metric").cast(pl.Int64))
    lift_chart(
        since_joining, alt.X("days:Q", title="Days counted since joining"), "Each user's first days"
    ).properties(width=520)
    return (since_joining,)


@app.cell(hide_code=True)
def _(mo, since_joining):
    _first, _last = since_joining["effect"][0], since_joining["effect"][-1]
    mo.md(f"""
    On the first day the lift is {_first:+.0%}. Over the first 14 days it is {_last:+.0%}. A test
    stopped after a few days would have promised far too much. The windows are one picture,
    not 14 tests: choose the one you decide on before you start.
    """)
    return


if __name__ == "__main__":
    app.run()
