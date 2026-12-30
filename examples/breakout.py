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
    incr.dashboard.table(incr.analyze(daily, onboarding, metrics=[minutes]))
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
    incr.dashboard.table(by_country)
    return (by_country,)


@app.cell(hide_code=True)
def _(by_country, mo):
    _open = [row.segment for row in by_country.rows if row.finding == "inconclusive"]
    mo.md(f"""
    It is tempting to read this as "it works everywhere but in {", ".join(_open)}". That is a
    mistake. Canada has the fewest users, so its interval is the widest. It holds zero, and it
    also holds the lift of every other country.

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
    incr.dashboard.table(by_platform)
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
def _(daily, incr, onboarding):
    spent = [incr.mean("minutes")]
    so_far = incr.analyze(daily, onboarding, metrics=spent, trend="cumulative")
    each_day = incr.analyze(daily, onboarding, metrics=spent, trend="daily")
    return each_day, so_far, spent


@app.cell
def _(each_day, incr, mo, so_far):
    mo.vstack(
        [
            mo.md("**Everything so far**"),
            incr.dashboard.table(so_far),
            mo.md("**Each day alone**"),
            incr.dashboard.table(each_day),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The effect starts high and comes down. The single days are noisier, and they show the
    fading better, because "everything so far" still carries the good first days.

    Every one of these rows reads `monitoring`. They are for watching and conclude nothing:
    with a verdict every day, some day would look good by chance.

    To see the metric itself, draw the two averages instead of the lift:
    """)
    return


@app.cell
def _(alt, each_day):
    averages = each_day.to_frame().unpivot(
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
def _(daily, incr, onboarding, spent):
    incr.dashboard.table(
        incr.analyze(daily, onboarding, metrics=spent, trend="cumulative", by="platform")
    )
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
def _(daily, incr, onboarding):
    windows = [
        incr.mean("minutes", days=days, name=f"{days} {'day' if days == 1 else 'days'}")
        for days in range(1, 15)
    ]
    since_joining = incr.analyze(daily, onboarding, metrics=windows)
    incr.dashboard.table(since_joining)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The top row is the lift on the first day, the bottom one over all 14 days. A test
    stopped after a few days would have promised far too much. The windows are one table,
    not 14 tests: choose the one you decide on before you start.
    """)
    return


if __name__ == "__main__":
    app.run()
