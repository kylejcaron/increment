# /// script
# [tool.marimo.display]
# theme = "light"
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")


@app.cell
def _():
    import tempfile
    from pathlib import Path

    import ibis
    import marimo as mo
    import numpy as np
    import pandas as pd
    from realistic_demo.generate import generate

    import increment as incr

    return Path, generate, ibis, incr, mo, np, pd, tempfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # One page for an experiment

    `incr.dashboard.show` takes what `incr.analyze` takes and draws one page for it, with
    four tabs: **Readout** gives the answer and the effects, **Explore** splits them by segment,
    over time and across overlapping experiments, **Health** checks the data, and **Report** is
    one sheet to print. Pick an experiment below.
    """)
    return


@app.cell
def _(Path, generate, ibis, incr):
    # Simulated Parquet files. The definitions name them from the repository's folder,
    # so start this notebook there.
    generate(
        Path("examples/realistic_demo/warehouse"), partitions=2, users_per_partition=2000, seed=42
    )
    definitions = incr.warehouse.load("examples/realistic_demo/definitions", ibis.duckdb.connect())
    symbols = {"revenue_per_user": "$", "average_order_value": "$", "checkout_latency_ms": "ms"}
    descriptions = {
        "checkout_redesign": "Shoppers get a one-page checkout in place of the old one.",
        "express_checkout": "Shoppers who reach checkout get a one-tap express pay button.",
    }
    return definitions, descriptions, symbols


@app.cell
def _(definitions, mo):
    experiment = mo.ui.dropdown(
        definitions.experiments, value="checkout_redesign", label="Experiment"
    )
    experiment
    return (experiment,)


@app.cell
def _(definitions, descriptions, experiment, incr, symbols):
    page = incr.dashboard.show(
        definitions.exposures(experiment.value),
        definitions.spec(experiment.value),
        by=["country"] if experiment.value == "checkout_redesign" else [],
        title=experiment.value.replace("_", " ").capitalize(),
        description=descriptions[experiment.value],
        symbols=symbols,
    )
    page
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **`checkout_redesign`** does not pass its plan. More shoppers order, but it is not
      shown that they come back nearly as often as before, and the plan asks for that.
    - **`express_checkout`** passes its plan. Its button is on the checkout page, so
      only shoppers who reached that page count: that is a *trigger*. The arms are then
      checked twice, among everyone assigned and among those who got there. Had the
      treatment changed who gets there, the page would not let the plan pass.

    ## Two experiments on the same accounts

    Four experiments run at once on the same accounts. `interactions=` takes the scan of
    `incr.overlap.scan`, and the Explore tab then shows which other experiment changes this
    one's effect.
    """)
    return


@app.cell
def _(np, pd):
    rng = np.random.default_rng(5)
    n = 60_000
    names = ["search_layout", "product_cards", "quick_filters", "search_tips"]
    draws = {name: rng.random(n) for name in names}
    # Off below 0.35, on below 0.7, and not in the experiment above that.
    searchers = pd.DataFrame(
        {"account": np.arange(n)}
        | {
            name: np.where(d < 0.35, "off", np.where(d < 0.7, "on", None))
            for name, d in draws.items()
        }
    )
    on_layout, on_cards = (searchers[name] == "on" for name in names[:2])
    searchers["saved"] = rng.random(n) < 0.31 + 0.03 * on_layout - 0.06 * (on_layout & on_cards)
    return names, searchers


@app.cell
def _(incr, names, searchers):
    clashes = incr.overlap.scan(
        searchers,
        arms=names,
        controls=["off"] * len(names),
        experiment="search_layout",
        unit="account",
        metrics=[incr.conversion("saved", better="higher")],
    )
    return (clashes,)


@app.cell
def _(clashes, incr, searchers):
    search_spec = incr.Spec(
        arm="search_layout",
        control="off",
        unit="account",
        design=incr.Randomized(allocation={"off": 0.5, "on": 0.5}),
        metrics=[incr.conversion("saved", role="primary", better="higher")],
    )
    incr.dashboard.show(
        searchers.dropna(subset=["search_layout"]),
        search_spec,
        title="Search layout",
        description="Accounts get a new search layout; the question is whether more save a search.",
        interactions=clashes,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Send it to somebody

    The same page as a file. It opens in any browser and loads nothing from the network.
    `parts` names the tabs to keep.
    """)
    return


@app.cell
def _(Path, definitions, descriptions, incr, mo, symbols, tempfile):
    file = Path(tempfile.mkdtemp()) / "checkout.html"
    incr.dashboard.html(
        definitions.exposures("checkout_redesign"),
        definitions.spec("checkout_redesign"),
        path=file,
        parts=["readout", "report"],
        title="Checkout redesign",
        description=descriptions["checkout_redesign"],
        symbols=symbols,
    )
    mo.download(file.read_bytes(), filename=file.name, label="checkout.html")
    return


if __name__ == "__main__":
    app.run()
