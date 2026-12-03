import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import shutil
    import tempfile
    from datetime import UTC, datetime
    from pathlib import Path

    import coeftable as ct
    import marimo as mo
    import numpy as np
    import polars as pl

    from increment import MetricSpec, Randomized, from_frame, run
    from increment.portfolio import ArchivedMetric, ExperimentArchive
    from increment.store import ParquetResultsStore
    from increment.synthesis import synthesize

    return (
        ArchivedMetric,
        ExperimentArchive,
        MetricSpec,
        ParquetResultsStore,
        Path,
        Randomized,
        UTC,
        ct,
        datetime,
        from_frame,
        json,
        mo,
        np,
        pl,
        run,
        shutil,
        synthesize,
        tempfile,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Combine repeated experiments

    A shop built a new checkout page. Instead of one global test, it ran the
    same A/B test separately in six countries: in each, half the accounts saw
    the current checkout and half saw the new one, and the shop measured
    revenue per account over the first 28 days.

    Four terms used below:

    - **Program**: what the six tests share, namely the change, what it is
      compared with, the metric and the 28-day window. It is written down once.
    - **Replication**: one country's test of that program. Each is an ordinary
      experiment with its own result.
    - **Combined effect**: the average effect across countries like these, with
      every country counting equally, and its confidence interval.
    - **Range for a new country**: where the true effect in one more comparable
      country is likely to fall. It is wider than the combined interval because
      the true effect can differ from country to country.

    The steps follow the order that keeps the combination honest. First write
    down how each country will be analyzed, record the program and register
    every country in an **experiment archive**, before any result is in. Then,
    as each country's test ends, analyze it as planned, save its run and add the
    run to the archive. Then combine. The notebook
    plays this out as a timeline: five countries finish first and the shop
    tries to combine while Brazil's test is still running; then Brazil reports
    and the shop combines again.

    The archive is one JSON file you can commit with your analysis code. The
    method and its assumptions are in
    [`docs/guides/replication-synthesis.md`](../docs/guides/replication-synthesis.md).

    The data are simulated, so each country's true effect is known.
    """)
    return


@app.cell(hide_code=True)
def _():
    SEED = 2026
    # country: (code, accounts per arm, share of accounts that buy,
    #           average order in USD, true revenue lift from the new checkout)
    COUNTRIES = {
        "United States": ("us", 20_000, 0.32, 55.0, 0.05),
        "United Kingdom": ("uk", 12_000, 0.30, 48.0, 0.07),
        "Germany": ("de", 8_000, 0.27, 52.0, 0.02),
        "France": ("fr", 6_000, 0.25, 45.0, 0.06),
        "Japan": ("jp", 4_000, 0.22, 60.0, 0.09),
        "Brazil": ("br", 2_500, 0.20, 30.0, 0.04),
    }
    # Spread of order values on the log scale: most orders are modest, a few are large.
    ORDER_SPREAD = 0.8
    return COUNTRIES, ORDER_SPREAD, SEED


@app.cell(hide_code=True)
def _(COUNTRIES, ORDER_SPREAD, SEED, np, pl):
    def simulate_country(rng, code, per_arm, buy_rate, average_order, lift):
        """One row per account: its arm and its 28-day revenue in USD."""
        arm = np.repeat(["current", "new"], per_arm)
        bought = rng.random(2 * per_arm) < buy_rate
        order = average_order * np.exp(
            rng.normal(-(ORDER_SPREAD**2) / 2, ORDER_SPREAD, 2 * per_arm)
        )
        uplift = np.where(arm == "new", 1 + lift, 1.0)
        return pl.DataFrame(
            {
                "account": [f"{code}-{i:05d}" for i in range(2 * per_arm)],
                "arm": arm,
                "revenue": np.where(bought, order * uplift, 0.0).round(2),
            }
        )

    rng = np.random.default_rng(SEED)
    accounts = {country: simulate_country(rng, *spec) for country, spec in COUNTRIES.items()}
    # Expected revenue per account is buy rate x average order; the lift scales it.
    true_effect = {
        country: buy_rate * average_order * lift
        for country, (_, _, buy_rate, average_order, lift) in COUNTRIES.items()
    }
    return accounts, true_effect


@app.cell(hide_code=True)
def _(COUNTRIES, accounts, mo, pl, true_effect):
    country_overview = pl.DataFrame(
        {
            "country": list(COUNTRIES),
            "accounts per arm": [COUNTRIES[c][1] for c in COUNTRIES],
            "revenue per account, current checkout (USD)": [
                accounts[c].filter(pl.col("arm") == "current")["revenue"].mean() for c in COUNTRIES
            ],
            "simulated true effect (USD)": [true_effect[c] for c in COUNTRIES],
        }
    ).with_columns(pl.selectors.float().round(2))
    mo.vstack(
        [
            mo.md(
                "Each country's data has one row per account: its arm and its 28-day "
                "revenue. Countries differ in size and in how much their accounts "
                "spend, so their results differ in precision."
            ),
            accounts["United States"].head(3),
            country_overview,
        ]
    )
    return


@app.cell
def _(Path, shutil, tempfile):
    # Scratch space for this session, removed when the notebook closes.
    workspace = tempfile.TemporaryDirectory(prefix="increment-replications-")
    scratch = Path(workspace.name)

    # A real archive is one file, committed with the analysis code, that every step
    # opens, updates and saves; this notebook gives each step its own copy instead,
    # so that any cell can be re-run on its own.
    def step_archive_path(copy_of=None):
        """Path for one step's archive file in a new folder, starting as a copy of ``copy_of``."""
        path = Path(tempfile.mkdtemp(dir=scratch)) / "archive.json"
        if copy_of is not None:
            shutil.copy(copy_of, path)
        return path

    return scratch, step_archive_path


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 1. Write down each country's analysis

    Before any test starts, fix how each country will be analyzed: its
    experiment ID, the arms, the metric, and the ordinary single-experiment
    analysis, `from_frame` then `run` with a results store, which saves the
    run. The archive later uses the experiment ID to match a saved run to its
    country.
    """)
    return


@app.cell
def _(COUNTRIES, MetricSpec, Randomized, accounts, from_frame, mo, run):
    experiment_ids = {country: f"checkout-{spec[0]}" for country, spec in COUNTRIES.items()}
    design = Randomized(
        control_group="current",
        allocation={"current": 0.5, "new": 0.5},
        allocation_scheme="independent",
    )
    metric = MetricSpec(name="revenue", type="mean")

    def analyze(country, store):
        """Analyze one country's test when it ends and save the run in ``store``."""
        experiment, reader = from_frame(
            accounts[country],
            shape="summary",
            unit="account",
            group="arm",
            experiment_id=experiment_ids[country],
            design=design,
            metrics=[metric],
        )
        return run(experiment, reader, results_store=store)

    mo.show_code(position="above")
    return analyze, experiment_ids, metric


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 2. Register the program and every country before any result

    `add_program` writes down once what every country's test shares. `register`
    adds one entry per country, with its planned sample size, before any of its
    results are read; `independence_group` says that no account appears in two
    countries' tests. Registering every country up front is what lets the
    archive notice later when one has not reported.
    """)
    return


@app.cell
def _(
    ArchivedMetric,
    COUNTRIES,
    ExperimentArchive,
    ParquetResultsStore,
    UTC,
    datetime,
    experiment_ids,
    metric,
    mo,
    scratch,
    step_archive_path,
):
    # Every saved run gets a new run ID, so re-running an analysis adds a run.
    store = ParquetResultsStore(scratch / "runs")
    archive_path = step_archive_path()
    archive = ExperimentArchive.create(archive_path)
    archive.add_program(
        "checkout-v1",
        intervention_class="checkout",
        intervention="new checkout page",
        comparator="current checkout page",
        population="countries where the shop sells online",
        observation_window="first 28 days after assignment",
        randomization_unit="account",
        control="current",
        treatment="new",
        one_fixed_look=True,  # each test is analyzed once, at its planned end
        independent_units=True,  # accounts are assigned independently
        metrics={
            metric.name: ArchivedMetric(
                "28-day revenue per assigned account",
                "USD per account",
                untransformed=True,
                finite_variance=True,
                positive_ratio_scale=True,
            )
        },
    )
    for setting, experiment_id in experiment_ids.items():
        planned = COUNTRIES[setting][1]
        archive.register(
            experiment_id,
            program="checkout-v1",
            setting=setting,
            independence_group=setting,
            protocol_id=f"{experiment_id}/28-day",
            registered_at=datetime(2026, 1, 5, tzinfo=UTC),
            planned_control=planned,
            planned_treatment=planned,
        )
    archive.save()
    mo.show_code(position="above")
    return archive_path, store


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 3. Five countries report

    Five tests end first. Each is analyzed, and `add_run` adds its saved run to
    the archive: it reopens the run from the store and checks that its
    experiment, arms and metric match the registration before recording it.
    Brazil's test is still running.

    Steps 3 and 5 each open the archive file the step before saved, as a later
    session would.
    """)
    return


@app.cell
def _(
    COUNTRIES,
    ExperimentArchive,
    analyze,
    archive_path,
    mo,
    step_archive_path,
    store,
):
    first_five = [country for country in COUNTRIES if country != "Brazil"]
    five_reported_path = step_archive_path(copy_of=archive_path)
    archive_with_five = ExperimentArchive.open(five_reported_path)
    own_results = {}
    for country in first_five:
        result = analyze(country, store)
        archive_with_five.add_run(store, result.run)
        own_results[country] = result.readout()[0]
    archive_with_five.save()
    mo.show_code(position="above")
    return archive_with_five, five_reported_path, own_results


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 4. Try to combine while Brazil is still running

    `replication_set` lists every registered country, whether or not its run
    was added, together with the choices that define the combined effect:

    - `model="exchangeable"`: the true effect may differ by country, and every
      country counts equally in the average.
    - `scale="difference"`: combine effects in USD per account.
    - `selection="outcome_independent"`: the countries were chosen before any
      result was seen.
    - `setting_effects="approximately_normal"`: across countries, true effects
      vary roughly symmetrically around their average, with no distinct groups.
    - `new_setting_independent_draw=True`: a new country is like one more draw
      from the same set of countries, which allows the range for a new country.

    `records` reads each country's saved run back from the store, and
    `synthesize` combines them.
    """)
    return


@app.cell
def _(archive_with_five, mo, store, synthesize):
    synthesis_choices = {
        "metric": "revenue",
        "model": "exchangeable",
        "scale": "difference",
        "selection": "outcome_independent",
        "setting_effects": "approximately_normal",
        "setting_effects_rationale": "similar online markets with no distinct groups of effects",
        "new_setting_independent_draw": True,
    }
    replications_before = archive_with_five.replication_set("checkout-v1", **synthesis_choices)
    records_before = archive_with_five.records(store, replications_before)
    combined_before = synthesize(replications_before, records_before)
    mo.show_code(position="above")
    return combined_before, records_before, synthesis_choices


@app.cell(hide_code=True)
def _(combined_before, mo, pl, records_before):
    missing = [r for r in records_before if r.status != "available"]
    mo.vstack(
        [
            mo.md(
                "**Combined result withheld.** "
                + ", ".join(
                    f"{r.member.setting} is registered but missing (`{r.reason.code}`)"
                    for r in missing
                )
                + f", so the combined effect (`{combined_before.mean.interval_reason.code}`) "
                "and the range for a new country are withheld. A registered country without "
                "a result stays in the list, and the combined effect waits for it, instead "
                "of quietly averaging only the countries that happened to report."
            ),
            pl.DataFrame(
                {
                    "Country": [r.member.setting for r in records_before],
                    "Status": [
                        r.status if r.reason is None else f"{r.status} ({r.reason.code})"
                        for r in records_before
                    ],
                }
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 5. Brazil reports

    Brazil's test ends. It is analyzed and its run added exactly like the
    others. Nothing is deleted or rebuilt: the archive keeps its registrations
    and gains one run.
    """)
    return


@app.cell
def _(
    ExperimentArchive,
    analyze,
    five_reported_path,
    json,
    mo,
    own_results,
    step_archive_path,
    store,
):
    brazil = analyze("Brazil", store)
    all_reported_path = step_archive_path(copy_of=five_reported_path)
    archive_with_all = ExperimentArchive.open(all_reported_path)
    archive_with_all.add_run(store, brazil.run)
    archive_with_all.save()
    own_estimates = own_results | {"Brazil": brazil.readout()[0]}
    archive_file = json.loads(all_reported_path.read_text())
    mo.show_code(position="above")
    return archive_file, archive_with_all, own_estimates


@app.cell(hide_code=True)
def _(archive_file, experiment_ids, pl, records_before):
    # Brazil in the archive in Step 4 and after Step 5.
    brazil_before = next(r for r in records_before if r.member.setting == "Brazil")
    brazil_after = archive_file["experiments"][experiment_ids["Brazil"]]["run"]
    pl.DataFrame(
        {
            "Brazil": ["in Step 4", "now"],
            "status": [f"{brazil_before.status} ({brazil_before.reason.code})", "run added"],
            "run ID": [None, brazil_after["run_id"]],
        }
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 6. Combine again

    The same choices as in Step 4, now with every registered country reported.
    """)
    return


@app.cell
def _(archive_with_all, mo, store, synthesis_choices, synthesize):
    replications = archive_with_all.replication_set("checkout-v1", **synthesis_choices)
    records = archive_with_all.records(store, replications)
    combined = synthesize(replications, records)
    mo.show_code(position="above")
    return (combined,)


@app.cell(hide_code=True)
def _(combined, mo):
    mo.md(f"""
    **Combined effect:** {combined.mean.point:+.2f} USD per account,
    95% interval [{combined.mean.lower:+.2f}, {combined.mean.upper:+.2f}].

    **Range for a new country:** [{combined.prediction.lower:+.2f},
    {combined.prediction.upper:+.2f}] USD per account.
    """)
    return


@app.cell(hide_code=True)
def _(COUNTRIES, combined, ct, experiment_ids, own_estimates, pl, true_effect):
    def usd(value):
        return f"{'-' if value < 0 else '+'}${abs(value):.2f}"

    omission = {s.experiment_id: s.omission_point for s in combined.studies}
    forest_rows = [
        {
            "section": "Each country",
            "Country": country,
            "estimate": own_estimates[country].abs_diff,
            "lower": own_estimates[country].abs_lb,
            "upper": own_estimates[country].abs_ub,
            "truth": usd(true_effect[country]),
            "without": usd(omission[experiment_ids[country]]),
        }
        for country in COUNTRIES
    ] + [
        {
            "section": "Combined",
            "Country": "All countries",
            "estimate": combined.mean.point,
            "lower": combined.mean.lower,
            "upper": combined.mean.upper,
            "truth": usd(sum(true_effect.values()) / len(true_effect)),
            "without": "",
        },
        {
            "section": "Combined",
            "Country": "A new country",
            "estimate": combined.prediction.center,
            "lower": combined.prediction.lower,
            "upper": combined.prediction.upper,
            "truth": "",
            "without": "",
        },
    ]
    (
        ct.CoefTable(
            pl.DataFrame(
                forest_rows,
                schema_overrides=dict.fromkeys(("estimate", "lower", "upper"), pl.Float64),
            ),
            rows="Country",
            groups="section",
            sort_rows=False,
        )
        .estimate(
            "Effect (USD per account)",
            "estimate",
            ci=("lower", "upper"),
            fmt=ct.Currency(decimals=2, signed=True),
        )
        .forest("Effect and 95% interval", of="Effect (USD per account)", width=260)
        .passthrough("Simulated true effect", "truth")
        .passthrough("Combined without this country", "without")
        .header(
            "New checkout: 28-day revenue per account, new minus current",
            "Each country's own result, the combined effect and the range for a new country",
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Reading the result

    - **Every country counts equally.** The United States has eight times as many
      accounts as Brazil, but the question is the average effect across
      countries, so each contributes one sixth. Its size shows up only as a
      narrower interval of its own.
    - **The range for a new country is wider than the combined interval.** The
      combined interval describes the average; a single new country can sit
      anywhere in the spread of country effects, and six countries pin that
      spread down only loosely.
    - **"Combined without this country"** shows how much the combined effect
      leans on each country. It is a sensitivity check, not a reason to drop a
      country after seeing its result.
    - **A missing country withholds the combined result.** In Step 4, Brazil was
      registered but its run not yet added: it stayed listed as missing
      (`run_not_added`), and the combined effect and the range were withheld
      until Step 5 added the run.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## What the archive file holds

    The program, one entry per country and a reference to each added run (its
    ID and content hashes). It holds no revenue numbers, so it can be
    committed with your analysis code; the outcomes stay in the results store.
    """)
    return


@app.cell
def _(archive_file, mo):
    mo.json(archive_file)
    return


if __name__ == "__main__":
    app.run()
