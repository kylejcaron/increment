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
    # Two rankers in one list

    A shop has two rankers for its search page. Each orders 30 items, and the page shows
    the top 10. Which ranker do users choose from? Show each user one list that mixes both
    rankers, and count the clicks on each ranker's items.

    The users are simulated, so the answer is known: the new ranker is better.
    """)


@app.cell(hide_code=True)
def _(np, pl):
    ITEMS, SHOWN, USERS, SEED = 30, 10, 600, 3

    def draw_user(rng, errors):
        taste, eager = rng.normal(size=ITEMS), rng.exponential(1.0)  # some users click far more
        current, new = [np.argsort(-(taste + rng.normal(0, e, ITEMS))).tolist() for e in errors]
        return taste, eager, current, new

    def merge(current, new, new_first, rng):
        """One page, as the guide describes. Each pair is a coin toss for who goes first."""
        page, placed, pair = [], set(), 0
        while len(page) < SHOWN:
            a = next(i for i in current if i not in placed)
            b = next(i for i in new if i not in placed)
            if a == b:  # both rankers agree: one place, no pair
                page.append((a, None, None))
                placed.add(a)
            else:
                order = [(a, "current"), (b, "new")]
                if rng.random() < new_first:
                    order.reverse()
                page += [(item, name, pair) for item, name in order]
                placed |= {a, b}
                pair += 1
        return page[:SHOWN]

    def clicks_on(taste, eager, items, rng):
        """Likelier at a high place, and for an item the user likes."""
        place = np.arange(1, len(items) + 1)
        chance = np.minimum(1, eager * 0.7 / place / (1 + np.exp(-1.5 * (taste[items] - 0.5))))
        return [item for item, p in zip(items, chance, strict=True) if rng.random() < p]

    def simulate(seed, errors=(1.5, 0.7), new_first=0.5):
        """The log: one row per place shown, one row per click."""
        rng = np.random.default_rng(seed)
        shown_rows, click_rows = [], []
        for user in range(USERS):
            taste, eager, current, new = draw_user(rng, errors)
            page = merge(current, new, new_first, rng)
            shown_rows += [(user, p, item, r, pr) for p, (item, r, pr) in enumerate(page, 1)]
            click_rows += [(user, i) for i in clicks_on(taste, eager, [i for i, _, _ in page], rng)]
        shown = pl.DataFrame(
            shown_rows,
            schema=["user", "position", "item", "ranker", "pair"],
            orient="row",
            infer_schema_length=None,
        )
        return shown, pl.DataFrame(click_rows, schema=["user", "item"], orient="row")

    def simulate_ab(seed, errors=(1.5, 0.7)):
        """One row per user: a coin picks the ranker, and the user sees its top 10."""
        rng = np.random.default_rng(seed)
        rows = []
        for user in range(USERS):
            taste, eager, current, new = draw_user(rng, errors)
            ranker, items = ("new", new) if rng.random() < 0.5 else ("current", current)
            rows.append((user, ranker, len(clicks_on(taste, eager, items[:SHOWN], rng))))
        return pl.DataFrame(rows, schema=["user", "ranker", "clicks"], orient="row")

    shown, clicked = simulate(SEED)
    return clicked, shown, SEED, simulate, simulate_ab


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## One user's page

    This is one user's 10 places. Each item is coloured by the ranker that placed it, and
    grey where both rankers put it. A coin decides which item of a pair goes first.
    """)


@app.cell(hide_code=True)
def _(alt, clicked, pl, shown):
    USER = 5
    clicked_here = clicked.filter(pl.col("user") == USER)["item"].to_list()
    one = shown.filter(pl.col("user") == USER).with_columns(
        placed=pl.col("ranker").fill_null("both agree"),
        name=pl.format("item {}", pl.col("item")),
        width=pl.lit(1.0),
        clicked_label=pl.when(pl.col("item").is_in(clicked_here))
        .then(pl.lit("clicked"))
        .otherwise(pl.lit("")),
    )
    _colours = alt.Scale(
        domain=["current", "new", "both agree"], range=["#4C78A8", "#F58518", "#8C8C8C"]
    )
    _base = alt.Chart(one).encode(y=alt.Y("position:O", title="place"))
    bars = _base.mark_bar(size=26, opacity=0.9).encode(
        x=alt.X("width:Q", axis=None, scale=alt.Scale(domain=[0, 1.4])),
        color=alt.Color(
            "placed:N", title="placed by", scale=_colours, legend=alt.Legend(orient="top")
        ),
    )
    names = _base.mark_text(align="left", dx=8, color="white", fontWeight="bold").encode(
        x=alt.value(0), text="name:N"
    )
    clicks = _base.mark_text(align="left", dx=6, color="black").encode(
        x="width:Q", text="clicked_label:N"
    )
    (bars + names + clicks).properties(width=340, height=300).configure_view(stroke=None)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## From the log to a table

    The table counts, for each user and ranker, the clicks on that ranker's items. It starts
    from what was shown, so a user who clicked nothing stays in, with 0.
    """)


@app.cell(hide_code=True)
def _(clicked, mo, pl, shown):
    def count_clicks(shown, clicked):
        per_item = clicked.group_by("user", "item").len("clicks")
        return (
            shown.join(per_item, on=["user", "item"], how="left")
            .filter(pl.col("ranker").is_not_null())
            .group_by("user", "ranker")
            .agg(pl.col("clicks").sum())
            .sort("user", "ranker")
        )

    per_user = count_clicks(shown, clicked)
    mo.show_code(per_user.head(6), position="above")
    return count_clicks, per_user


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Was the merge fair?

    The merge is fair when neither ranker is put first more often.
    """)


@app.cell(hide_code=True)
def _(mo, pl, shown):
    def count_first_picks(shown):
        return {"current": 0, "new": 0} | dict(
            shown.filter(pl.col("pair").is_not_null())
            .sort("position")
            .group_by("user", "pair")
            .agg(pl.col("ranker").first())
            .group_by("ranker")
            .len()
            .sort("ranker")
            .iter_rows()
        )

    first_picks = count_first_picks(shown)
    mo.show_code(first_picks, position="above")
    return count_first_picks, first_picks


@app.cell(hide_code=True)
def _(first_picks, mo):
    mo.md(f"""
    New was first in {first_picks["new"]:,} of {sum(first_picks.values()):,} pairs, and current in
    {first_picks["current"]:,}. That is close to half each, as a fair merge gives.

    ## Which ranker wins?

    The interleaved design compares each user's clicks on the two rankers' items with each
    other. It also takes the first picks, and uses them to check the merge.
    """)


@app.cell(hide_code=True)
def _(first_picks, incr, mo, per_user):
    result = incr.analyze(
        per_user,
        unit="user",
        arm="ranker",
        control="current",
        design=incr.Interleaved(first_picks=first_picks),
        metrics=[incr.mean("clicks", role="primary", better="higher")],
    )
    mo.show_code(result, position="above")
    return (result,)


@app.cell(hide_code=True)
def _(mo, result):
    row = result.to_frame().row(0, named=True)
    mo.md(f"""
    New's items earned {row["treatment"]:.2f} clicks per user, and current's
    {row["control"]:.2f}. That is a lift of {row["effect"]:.0%}, and anything from
    {row["effect_lower"]:.0%} to {row["effect_upper"]:.0%} fits the data. The verdict is
    `{result.decision.verdict}`.

    The chart counts users by their gap: clicks on new's items minus clicks on current's.
    Orange bars are users who clicked more on new.
    """)
    return (row,)


@app.cell(hide_code=True)
def _(alt, per_user, pl):
    gap = (
        per_user.with_columns(pl.col("clicks").cast(pl.Int64))  # counts are unsigned: no 0 - 1
        .pivot(on="ranker", index="user", values="clicks")
        .fill_null(0)
        .with_columns(gap=pl.col("new") - pl.col("current"))
        .group_by("gap")
        .len("users")
        .with_columns(
            ahead=pl.col("gap").sign().replace_strict({1: "new", -1: "current", 0: "neither"})
        )
    )
    _colours = alt.Scale(
        domain=["current", "neither", "new"], range=["#4C78A8", "#8C8C8C", "#F58518"]
    )
    alt.Chart(gap).mark_bar(size=40).encode(
        x=alt.X(
            "gap:Q",
            axis=alt.Axis(tickMinStep=1, format="d"),
            title="clicks on new minus clicks on current, per user",
        ),
        y=alt.Y("users:Q", title="users"),
        color=alt.Color(
            "ahead:N", title="more clicks on", scale=_colours, legend=alt.Legend(orient="top")
        ),
    ).properties(width=420, height=240)


@app.cell(hide_code=True)
def _(SEED, mo, simulate):
    broken_shown, broken_clicked = simulate(SEED, errors=(1.5, 1.5), new_first=0.8)
    mo.md(r"""
    ## When the merge is not fair

    Now the merge is biased: it puts the new ranker first in about 80% of pairs. Both
    rankers are equally good this time, so neither should win.
    """)
    return broken_clicked, broken_shown


@app.cell(hide_code=True)
def _(broken_clicked, broken_shown, count_clicks, count_first_picks, incr, mo):
    broken = incr.analyze(
        count_clicks(broken_shown, broken_clicked),
        unit="user",
        arm="ranker",
        control="current",
        design=incr.Interleaved(first_picks=count_first_picks(broken_shown)),
        metrics=[incr.mean("clicks", role="primary", better="higher")],
    )
    mo.show_code(broken, position="above")
    return (broken,)


@app.cell(hide_code=True)
def _(broken, broken_shown, count_first_picks, mo):
    picks = count_first_picks(broken_shown)
    mo.md(f"""
    The row says `{broken.to_frame()["finding"][0]}` for new, yet the verdict is
    `{broken.decision.verdict}`, for the reason `{", ".join(broken.decision.reasons)}`.
    New was first in {picks["new"]:,} of {sum(picks.values()):,} pairs. Higher places get more
    clicks, so the row looks better for that reason alone. Find the fault in the merge first.
    """)


@app.cell(hide_code=True)
def _(SEED, mo, simulate_ab):
    ab_data = simulate_ab(SEED)
    mo.md(r"""
    ## Beside an A/B test

    The usual alternative splits the users. Each one is drawn to one ranker by a coin and
    sees only that ranker's top 10.
    """)
    return (ab_data,)


@app.cell(hide_code=True)
def _(ab_data, incr, mo):
    ab_result = incr.analyze(
        ab_data,
        unit="user",
        arm="ranker",
        control="current",
        design=incr.Randomized(allocation={"current": 0.5, "new": 0.5}),
        metrics=[incr.mean("clicks", role="primary", better="higher")],
    )
    mo.show_code(ab_result, position="above")
    return (ab_result,)


@app.cell(hide_code=True)
def _(ab_result, mo):
    _ab = ab_result.to_frame().row(0, named=True)
    mo.md(f"""
    The A/B test's lift is {_ab["effect"]:.0%}, with an interval from
    {_ab["effect_lower"]:.0%} to {_ab["effect_upper"]:.0%}: `{_ab["finding"]}`. Some users click
    far more than others, and that hides a difference between two groups of users.
    Interleaving compares each user with themselves. The verdict `{ab_result.decision.verdict}`
    means here only that the primary metric is not shown to be better.

    Both lifts are below, with their intervals. The dashed line marks no change.
    """)


@app.cell(hide_code=True)
def _(ab_result, alt, pl, row):
    _ab = ab_result.to_frame().row(0, named=True)
    lifts = pl.DataFrame(
        {
            "test": ["interleaving", "A/B test"],
            "lift": [row["effect"], _ab["effect"]],
            "lower": [row["effect_lower"], _ab["effect_lower"]],
            "upper": [row["effect_upper"], _ab["effect_upper"]],
        }
    )
    _base = alt.Chart(lifts).encode(y=alt.Y("test:N", title=None, sort=None))
    axis = alt.Axis(format="%")
    (
        _base.mark_rule(strokeWidth=2).encode(
            x=alt.X("lower:Q", title="lift in clicks, new over current", axis=axis),
            x2="upper:Q",
        )
        + _base.mark_point(filled=True, size=90).encode(x=alt.X("lift:Q", axis=axis))
        + alt.Chart().mark_rule(strokeDash=[4, 4]).encode(x=alt.datum(0))
    ).properties(width=380, height=100)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The two lifts are not the same quantity. Interleaving says whose items users choose when
    both are on the page. Only an A/B test says what a rollout would change. This is one run;
    another draw of users gives other numbers.

    ## Before you use it

    - Log the ranker and the pair for every place you show. These cannot be rebuilt later.
    - Try it first with the present ranker against itself, with both lists shuffled a little.
    - Use it to choose between two rankers. For what a rollout would change, run an A/B test.
    """)


if __name__ == "__main__":
    app.run()
