# /// script
# [tool.marimo.display]
# theme = "light"
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", css_file="dashboard.css")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import _dashboard_demo as demo
    import ibis
    import interaction_discovery as interaction_demo

    import increment
    from increment.dashboard import DashboardConfig, prepare_dashboard, render_dashboard
    from increment.overlap import prepare_interactions
    from increment.workflows import experiment_definition

    return (
        DashboardConfig,
        Path,
        TemporaryDirectory,
        demo,
        experiment_definition,
        ibis,
        increment,
        interaction_demo,
        prepare_dashboard,
        prepare_interactions,
        render_dashboard,
    )


@app.cell(hide_code=True)
def _(mo):
    demo_input = mo.ui.dropdown(
        options=(
            "General dashboard",
            "Automatic interactions",
            "Automatic interactions: missing archive",
            "Automatic interactions: restored archive",
        ),
        value="General dashboard",
        label="Input",
    )
    demo_input
    return (demo_input,)


@app.cell(hide_code=True)
def _(demo, demo_input, interaction_demo, mo):
    choices = (
        demo.EXPERIMENTS
        if demo_input.value == "General dashboard"
        else interaction_demo.EXPERIMENTS
    )
    experiment_name = mo.ui.dropdown(options=choices, value=choices[0], label="Experiment")
    include_combination = mo.ui.checkbox(value=True, label="Include four-experiment comparison")
    mo.hstack(
        [experiment_name]
        if demo_input.value == "General dashboard"
        else [experiment_name, include_combination],
        justify="start",
        wrap=True,
    )
    return experiment_name, include_combination


@app.cell(hide_code=True)
def _(
    DashboardConfig,
    Path,
    demo,
    experiment_definition,
    ibis,
    increment,
    prepare_dashboard,
):
    def prepare_general(name):
        manifest = demo.ensure_demo_warehouse(Path.cwd())
        con = ibis.duckdb.connect()
        try:
            experiment, reader = increment.from_definitions(
                demo.DEFINITIONS,
                con,
                experiment_name=name,
                source_snapshot_evidence=demo.snapshot_evidence(manifest),
            )
            try:
                definition = experiment_definition(experiment, reader)
                config = DashboardConfig(
                    expected_allocation=definition.allocation,
                    title=definition.name.replace("_", " ").capitalize(),
                    source_label="Synthetic snapshot",
                    metric_units={
                        "revenue_per_user": "USD",
                        "average_order_value": "USD",
                        "checkout_latency_ms": "ms",
                    },
                    provenance=demo.demo_provenance(manifest),
                )
                snapshot = prepare_dashboard(experiment, reader, config=config)
            finally:
                reader.close()
        finally:
            con.disconnect()
        return experiment, snapshot

    return (prepare_general,)


@app.cell
def _(
    Path,
    TemporaryDirectory,
    demo_input,
    experiment_name,
    include_combination,
    interaction_demo,
    mo,
    prepare_dashboard,
    prepare_general,
    prepare_interactions,
):
    if demo_input.value == "General dashboard":
        experiment, snapshot = prepare_general(experiment_name.value)
    else:
        with (
            TemporaryDirectory() as directory,
            interaction_demo.open_example(
                Path(directory),
                focal=experiment_name.value,
                combinations=include_combination.value,
                missing_archive=demo_input.value == "Automatic interactions: missing archive",
            ) as automatic,
        ):
            experiment = automatic.experiment
            interactions = prepare_interactions(
                experiment,
                automatic.reader,
                history=automatic.history,
                cutoff=automatic.cutoff,
                combinations=automatic.combinations,
            )
            snapshot = prepare_dashboard(
                experiment,
                automatic.reader,
                config=automatic.config,
                interactions=interactions,
            )
    mo.show_code(position="above")
    return experiment, snapshot


@app.cell(hide_code=True)
def _(experiment, render_dashboard, snapshot):
    render_dashboard(experiment, snapshot=snapshot)
    return


if __name__ == "__main__":
    app.run()
