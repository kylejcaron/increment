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
    # Two experiments on the same accounts

    A new checkout and a promotion run at the same time, and every account is in both.
    That is fine as long as one does not change what the other does. Here it does: each
    brings more orders alone, and together they bring fewer than the checkout alone.

    Give one row per account and one column per experiment, with the arm it got.
    """)
    return


@app.cell(hide_code=True)
def _(np, pl):
    _rng = np.random.default_rng(1)
    _checkout, _promotion = _rng.random((2, 2400)) < 0.5
    accounts = pl.DataFrame(
        {
            "account": np.arange(2400),
            "checkout": np.where(_checkout, "on", "off"),
            "promotion": np.where(_promotion, "on", "off"),
            "orders": _rng.poisson(
                10 + 4 * _checkout + 3 * _promotion - 5 * (_checkout & _promotion)
            ),
        }
    )
    accounts.head(3)
    return (accounts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## May we launch both?

    `compare` names what to test. Choose it before you look, because these tests share the
    5% chance of a false alarm.

    - `both`: launch both, against neither. To pass, both must win here, and neither change
      may be shown to do harm beside the other.
    - `promotion with checkout on`: add the promotion once the checkout is there.
    - `interaction`: how much the effect of the checkout changes beside the promotion.
    """)
    return


@app.cell
def _(accounts, incr):
    half = {"off": 0.5, "on": 0.5}
    together = incr.overlap.analyze(
        accounts,
        arms=["checkout", "promotion"],
        controls=["off", "off"],
        unit="account",
        metrics=[incr.mean("orders", role="primary", better="higher")],
        allocations=[half, half],
        compare=["both", "promotion with checkout on", "interaction"],
    )
    together
    return (together,)


@app.cell(hide_code=True)
def _(mo, together):
    _both = together.row(comparison="both")
    _add = together.row(comparison="promotion with checkout on")
    _inter = together.row(comparison="interaction")
    mo.md(f"""
    - **Do not launch both:** the print says `{together.decision.verdict}`. With the checkout
      on, the promotion changes orders by {_add.effect:.1f}. The checkout alone is better.
    - **Both still beat neither,** by {_both.effect:.1f} orders per account. Had you looked at
      that row alone, you would have launched the worse of two good choices.
    - **The reason is the interaction.** The checkout adds {_inter.off:.1f} orders without
      the promotion and changes them by {_inter.on:.1f} beside it, a difference of
      {_inter.effect:.1f}.

    Leave out `compare`, and the verdict is the same: it looks at each change alone anyway,
    and tells you which comparison to ask for.
    """)
    return


@app.cell(hide_code=True)
def _(accounts, alt, pl):
    _means = accounts.group_by("checkout", "promotion").agg(pl.col("orders").mean())
    alt.Chart(_means).mark_line(point=alt.OverlayMarkDef(size=80)).encode(
        x=alt.X("checkout:N", title="checkout", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("orders:Q", title="orders per account", scale=alt.Scale(zero=False)),
        color=alt.Color("promotion:N", title="promotion"),
    ).properties(width=320, height=240)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Without an interaction the two lines would run side by side.

    ## Would we see it?

    An interaction is much harder to find than an effect. Try it before you start: imagine
    accounts for each of the four groups, and let `simulate` run the experiment many times.
    Here 20% get the checkout and 10% the promotion, and together they bring 2 orders fewer
    than the two effects add up to.
    """)
    return


@app.cell
def _(incr, pl):
    imagined = pl.DataFrame(
        [
            {"checkout": checkout, "promotion": promotion, "orders": mean + spread}
            for checkout, promotion, mean in [
                ("off", "off", 10),
                ("on", "off", 11),
                ("off", "on", 13),
                ("on", "on", 12),
            ]
            for spread in (-6, -2, 2, 6)
        ]
    )

    def chance(units):
        return incr.overlap.simulate(
            imagined,
            units=units,
            arms=["checkout", "promotion"],
            controls=["off", "off"],
            allocations=[{"off": 0.8, "on": 0.2}, {"off": 0.9, "on": 0.1}],
            metrics=[incr.mean("orders")],
            seed=321,
        )

    small, large = chance(1_200), chance(4_000)
    small
    return large, small


@app.cell(hide_code=True)
def _(large, mo, small):
    _few, _many = small.rows[0], large.rows[0]
    mo.md(f"""
    With 1,200 accounts it is found in {_few.chance:.0%} of the runs. The last line says
    why: very few accounts get both. `ready` is the share of runs in which the groups are
    large enough to test at all. With 4,000 accounts it is found in {_many.chance:.0%}.

    ## Which of many experiments clash?

    Now a search page with four experiments. An empty value means that the account is not in
    that one. `scan` compares pairs, and with `experiment` only those of your own. Name
    every experiment you would have looked at, not only the suspicious ones.
    """)
    return


@app.cell(hide_code=True)
def _(np, pl):
    _rng = np.random.default_rng(5)
    _n = 60_000
    experiments = ["search_layout", "product_cards", "quick_filters", "search_tips"]
    _arms = {name: _rng.random(_n) for name in experiments}  # below 0.35 off, below 0.7 on
    _on = {name: (draw >= 0.35) & (draw < 0.7) for name, draw in _arms.items()}
    _chance = (
        0.31 + 0.03 * _on["search_layout"] - 0.06 * (_on["search_layout"] & _on["product_cards"])
    )
    searchers = pl.DataFrame({"account": np.arange(_n), **_arms}).with_columns(
        pl.when(pl.col(name) < 0.35)
        .then(pl.lit("off"))
        .when(pl.col(name) < 0.7)
        .then(pl.lit("on"))
        .alias(name)
        for name in experiments
    )
    searchers = searchers.with_columns(saved=pl.Series(_rng.random(_n) < _chance))
    searchers.head(3)
    return experiments, searchers


@app.cell
def _(experiments, incr, searchers):
    clashes = incr.overlap.scan(
        searchers,
        arms=experiments,
        controls=["off"] * 4,
        experiment="search_layout",
        unit="account",
        metrics=[incr.conversion("saved", better="higher")],
    )
    clashes
    return (clashes,)


@app.cell(hide_code=True)
def _(clashes, mo):
    _off = clashes.row(other="product_cards", comparison="other off")
    _on = clashes.row(other="product_cards", comparison="other on")
    mo.md(f"""
    One clash: with `product_cards` off, the new layout raises the share of accounts that
    save a search by {_off.effect * 100:.1f} points; with it on, the share changes by
    {_on.effect * 100:.1f} points. The interactions with the other two are `inconclusive`.
    That is no proof of none: the print says how large one could still be.

    What to do about a clash: run the two one after the other, or decide which one stays and
    read the other's effect in that group.
    """)
    return


if __name__ == "__main__":
    app.run()
