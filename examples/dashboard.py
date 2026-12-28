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
    from realistic_demo.generate import generate

    import increment as incr

    return Path, generate, ibis, incr, mo, tempfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # One page for an experiment

    `incr.dashboard.show` takes what `incr.analyze` takes and draws the page to share:
    the answer first, then the effects, the segments, the days and the data checks. Pick
    one of the two experiments of a shop.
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
    return definitions, symbols


@app.cell
def _(definitions, mo):
    experiment = mo.ui.dropdown(
        definitions.experiments, value="checkout_redesign", label="Experiment"
    )
    experiment
    return (experiment,)


@app.cell
def _(definitions, experiment, incr, symbols):
    page = incr.dashboard.show(
        definitions.exposures(experiment.value),
        definitions.spec(experiment.value),
        by=["country"] if experiment.value == "checkout_redesign" else [],
        title=experiment.value.replace("_", " ").capitalize(),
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

    ## Send it to somebody

    The same page as a file. It opens in any browser and loads nothing from the network.
    `parts` names the sections to keep.
    """)
    return


@app.cell
def _(Path, definitions, incr, mo, symbols, tempfile):
    file = Path(tempfile.mkdtemp()) / "checkout.html"
    incr.dashboard.html(
        definitions.exposures("checkout_redesign"),
        definitions.spec("checkout_redesign"),
        path=file,
        parts=["answer", "results"],
        title="Checkout redesign",
        symbols=symbols,
    )
    mo.download(file.read_bytes(), filename=file.name, label="checkout.html")
    return


if __name__ == "__main__":
    app.run()
