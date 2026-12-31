import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import coeftable as ct
    import marimo as mo
    import numpy as np
    import polars as pl

    import increment as incr

    return alt, ct, incr, mo, np, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Two rankers in one list

    A shop has two rankers for its search page: each orders 30 items, and the page shows
    the top 10. Each user sees one list that mixes both. The users are simulated, so the
    answer is known: the new ranker is better.
    """)


@app.cell(hide_code=True)
def _(incr, np, pl):
    ITEMS, SHOWN, USERS, SEED = 30, 10, 600, 1

    def draw_user(seed, user, errors=(1.5, 0.7)):
        """One user's taste, eagerness and the two rankers' lists, from the user's own rng."""
        rng = np.random.default_rng([seed, user])
        taste, eager = rng.normal(size=ITEMS), rng.exponential(1.0)  # some users click far more
        current, new = [
            [f"item-{i}" for i in np.argsort(-(taste + rng.normal(0, e, ITEMS)))] for e in errors
        ]
        return rng, taste, eager, current, new

    def swap_pairs(rows, rng):
        """The fault: after the merge, swap a pair in 60% of cases where current's item is first."""
        for p in range(len(rows) - 1):
            first, second = rows[p], rows[p + 1]
            if first["pair"] is not None and first["pair"] == second["pair"]:
                if first["ranker"] == "current" and rng.random() < 0.6:
                    rows[p], rows[p + 1] = {**second, "position": p}, {**first, "position": p + 1}
        return rows

    def clicks_on(taste, eager, items, rng):
        # Likelier at a high place, and for an item the user likes.
        place = np.arange(1, len(items) + 1)
        liked = taste[[int(item.removeprefix("item-")) for item in items]]
        chance = np.minimum(1, eager * 0.7 / place / (1 + np.exp(-1.5 * (liked - 0.5))))
        return [item for item, p in zip(items, chance, strict=True) if rng.random() < p]

    def simulate(seed, errors=(1.5, 0.7), faulty=False):
        """One row per place shown, one row per click. `faulty` adds the fault after the merge."""
        shown_rows, click_rows = [], []
        for user in range(USERS):
            rng, taste, eager, current, new = draw_user(seed, user, errors)
            name, request = f"user-{user}", f"req-{user}"
            merged = incr.assignment.interleave(
                "ranking", name, request, {"current": current, "new": new}
            )
            rows = merged.rows()
            page = (swap_pairs(rows, rng) if faulty else rows)[:SHOWN]
            shown_rows += [{"user": name, **row} for row in page]
            items = clicks_on(taste, eager, [row["item"] for row in page], rng)
            click_rows += [(name, request, item) for item in items]
        shown = pl.DataFrame(shown_rows, infer_schema_length=None)
        clicked = pl.DataFrame(click_rows, schema=["user", "request", "item"], orient="row")
        return shown, clicked

    def simulate_ab(seed, errors=(1.5, 0.7)):
        rows = []
        for user in range(USERS):
            rng, taste, eager, current, new = draw_user(seed, user, errors)
            ranker, items = ("new", new) if rng.random() < 0.5 else ("current", current)
            rows.append((f"user-{user}", ranker, len(clicks_on(taste, eager, items[:SHOWN], rng))))
        return pl.DataFrame(rows, schema=["user", "ranker", "clicks"], orient="row")

    shown, clicked = simulate(SEED)
    return clicked, draw_user, shown, SEED, simulate, simulate_ab


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Mix the two lists

    One user's two lists go in, and one list comes out. `rows()` is what to log: here are
    its first four rows.
    """)


@app.cell(hide_code=True)
def _(SEED, draw_user):
    USER = "user-13"
    *_, current_items, new_items = draw_user(SEED, 13)
    return USER, current_items, new_items


@app.cell(hide_code=True)
def _(current_items, incr, mo, new_items, pl):
    merged = incr.assignment.interleave(
        "ranking", "user-13", "req-13", {"current": current_items, "new": new_items}
    )
    mo.show_code(pl.DataFrame(merged.rows()[:4]), position="above")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Where the two rankers disagree, their items form a pair, and a fair coin decides which
    goes first. An item that both would place next belongs to neither. The same ids and the
    same lists always give the same merged list.

    This is that user's page, 10 places.
    """)


@app.cell(hide_code=True)
def _(USER, alt, clicked, pl, shown):
    clicked_here = clicked.filter(pl.col("user") == USER)["item"].to_list()
    one = shown.filter(pl.col("user") == USER).with_columns(
        place=pl.col("position") + 1,
        placed=pl.col("ranker").fill_null("both agree"),
        width=pl.lit(1.0),
        clicked_label=pl.when(pl.col("item").is_in(clicked_here))
        .then(pl.lit("clicked"))
        .otherwise(pl.lit("")),
    )
    _colours = alt.Scale(
        domain=["current", "new", "both agree"], range=["#4C78A8", "#F58518", "#8C8C8C"]
    )
    _base = alt.Chart(one).encode(y=alt.Y("place:O", title="place"))
    bars = _base.mark_bar(size=26, opacity=0.9).encode(
        x=alt.X("width:Q", axis=None, scale=alt.Scale(domain=[0, 1.4])),
        color=alt.Color(
            "placed:N", title="placed by", scale=_colours, legend=alt.Legend(orient="top")
        ),
    )
    names = _base.mark_text(align="left", dx=8, color="white", fontWeight="bold").encode(
        x=alt.value(0), text="item:N"
    )
    clicks = _base.mark_text(align="left", dx=6, color="black").encode(
        x="width:Q", text="clicked_label:N"
    )
    (bars + names + clicks).properties(width=340, height=300).configure_view(stroke=None)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## From the log to a table

    The table counts each user's clicks on each ranker's items. A user with no clicks stays
    in, with 0.
    """)


@app.cell(hide_code=True)
def _(clicked, mo, pl, shown):
    def count_clicks(shown, clicked):
        per_item = clicked.group_by("user", "request", "item").len("clicks")
        return (
            shown.join(per_item, on=["user", "request", "item"], how="left")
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

    With a fair coin, each ranker's item is first in about half of the pairs. Count them, as
    a fault in the page can still favour one side.
    """)


@app.cell(hide_code=True)
def _(mo, pl, shown):
    def count_first_picks(shown):
        firsts = shown.filter(pl.col("pair").is_not_null()).sort("position")
        firsts = firsts.group_by("user", "request", "pair").agg(pl.col("ranker").first())
        return {"current": 0, "new": 0} | dict(firsts.group_by("ranker").len().iter_rows())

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
    _row = result.row()
    mo.md(f"""
    New's items earned {_row.treatment:.2f} clicks per user, and current's
    {_row.control:.2f}. That is a lift of {_row.effect:.0%}, and anything from
    {_row.effect_lower:.0%} to {_row.effect_upper:.0%} fits the data. The verdict is
    `{result.decision.verdict}`.

    The chart counts users by their gap: clicks on new's items minus clicks on current's.
    Orange bars are users who clicked more on new.
    """)


@app.cell(hide_code=True)
def _(alt, per_user, pl):
    # int cast: the counts are unsigned, so a difference could wrap around
    gap = (
        per_user.with_columns(pl.col("clicks").cast(pl.Int64))
        .pivot(on="ranker", index="user", values="clicks")
        .fill_null(0)
        .group_by(gap=pl.col("new") - pl.col("current"))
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
            title="clicks on new minus current, per user",
        ),
        y=alt.Y("users:Q", title="users"),
        color=alt.Color(
            "ahead:N", title="more clicks on", scale=_colours, legend=alt.Legend(orient="top")
        ),
    ).properties(width=420, height=240)


@app.cell(hide_code=True)
def _(SEED, mo, simulate):
    broken_shown, broken_clicked = simulate(SEED, errors=(1.5, 1.5), faulty=True)
    mo.md(r"""
    ## When the page is not fair

    Now the fault comes after the merge: where current's item is first in a pair, the page
    swaps the two in 60% of cases, so new is first in about 80% of pairs. Both rankers are
    equally good, so neither should win.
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
    clicks, so the row looks better for that reason alone. Find the fault in the page first.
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
    {_ab["effect_lower"]:.0%} to {_ab["effect_upper"]:.0%}: `{_ab["finding"]}`. The verdict
    `{ab_result.decision.verdict}` means here only that the primary metric is not shown to be
    better.

    Interleaving gets more from the same users: each one tests both rankers, and is compared
    with themselves. Both tests are in one table below, with 95% intervals.
    """)


@app.cell(hide_code=True)
def _(ab_result, ct, mo, pl, result):
    both = pl.concat([result.to_frame(), ab_result.to_frame()]).with_columns(
        test=pl.Series(["Interleaving", "A/B test"])
    )
    table = (
        ct.CoefTable(both, rows="test")
        .estimate(
            "Lift",
            "effect",
            ci=("effect_lower", "effect_upper"),
            fmt=ct.Percent(decimals=0, scale=100),
        )
        .forest("New over current", of="Lift", width=180)
        .passthrough("Finding", "finding")
    )
    mo.show_code(table, position="above")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Only the interleaved interval stays clear of 0. Do not compare the sizes of the two
    lifts: interleaving says whose items users choose, and only an A/B test says what a
    rollout would change. Another draw of users gives other numbers.

    ## Before you use it

    - Log the rows of `merged.rows()` for every list you show: the ranker and the pair
      cannot be rebuilt later.
    - Try it first with the present ranker against itself, with both lists shuffled a little.
    - Use it to choose between two rankers; run an A/B test for a rollout.
    """)


if __name__ == "__main__":
    app.run()
