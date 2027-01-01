import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import math
    import tempfile
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import polars as pl
    from coeftable import CoefTable, Estimate, Forest, Percent

    import increment as incr

    return CoefTable, Estimate, Forest, Path, Percent, incr, math, mo, np, pl, tempfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # What do many experiments say together?

    A team ran a year of experiments on revenue and saved each result. Reading them together is
    a meta-analysis: how much did they move revenue on average, what will the next one do, what
    did the launches add up to, and is it one effect or many? The experiments are simulated, so
    each true lift is known. The package never sees it.
    """)
    return


@app.cell
def _():
    SEED = 7
    COUNT = 24  # experiments with a saved result
    return COUNT, SEED


@app.cell(hide_code=True)
def _(COUNT, SEED, incr, np, pl):
    USERS, MEAN = 20_000, 10.0  # per experiment; control's true revenue per user

    def _simulate(rng, lifts, chose=False):
        """One row per user. `lifts` maps each treatment arm to its true lift. With `chose`,
        users pick their arm, and long-standing ones pick it more often and spend more."""
        level = rng.lognormal(np.log(MEAN) - 0.24, np.sqrt(0.48), USERS)
        tenure = rng.gamma(2.0, 100.0, USERS)
        if chose:
            odds = np.exp(0.3 * (tenure - 200) / 141)
            arm = np.where(rng.random(USERS) < odds / (1 + odds), "treatment", "control")
            level = level * (0.7 + 0.3 * tenure / tenure.mean())
        else:
            arm = rng.choice(["control", *lifts], USERS)
        multiplier = np.ones(USERS)
        for name, lift in lifts.items():
            multiplier[arm == name] += lift
        return pl.DataFrame(
            {
                "user_id": np.arange(USERS),
                "variant": arm,
                "revenue": level * rng.lognormal(-0.125, 0.5, USERS) * multiplier,
                "pre_revenue": level * rng.lognormal(-0.125, 0.5, USERS),
                "tenure_days": tenure,
            }
        )

    _rng = np.random.default_rng(SEED)
    _names = [f"exp {i:02d}" for i in range(1, COUNT - 3)]
    _names += ["search ranking", "recommendations", "pricing page", "loyalty signup"]
    experiments, true_lift = {}, {}
    for _name in _names:
        _mean, _spread = (0.07, 0.03) if _rng.random() < 0.2 else (0.005, 0.01)
        _arms = ["treatment", "treatment_b"] if _name == "pricing page" else ["treatment"]
        _lifts = {arm: float(_rng.normal(_mean, _spread)) for arm in _arms}
        true_lift[_name] = _lifts["treatment"]
        _users = _simulate(_rng, _lifts, chose=_name == "loyalty signup")
        _covariate = ["pre_revenue"] if _name in ("search ranking", "recommendations") else None
        _shares = {arm: 1 / (len(_arms) + 1) for arm in ["control", *_arms]}
        _design = incr.Randomized(allocation=_shares)
        if _name == "loyalty signup":
            _design = incr.Observational(adjust=["tenure_days"])
        _metric = incr.mean("revenue", better="higher", covariate=_covariate)
        experiments[_name] = (_users, _design, _metric)
    return MEAN, experiments, true_lift


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Save each result as you go

    Analyze each experiment with `incr.analyze`, then keep the result with
    `store.save(result, name)`. The table for the meta-analysis names the experiments, says which
    launched, and how many `units` got the change. Here a change launched where its finding was
    `better`, and `onboarding` was never saved.

    A saved result keeps each arm's average and its error (`control_se` and `treatment_se` in
    full detail), which is what reading experiments together needs.
    """)
    return


@app.cell
def _(Path, experiments, incr, pl, tempfile):
    folder = tempfile.TemporaryDirectory()
    store = incr.Store(Path(folder.name) / "results")
    for _name, (_users, _design, _metric) in experiments.items():
        _result = incr.analyze(
            _users,
            arm="variant",
            control="control",
            unit="user_id",
            design=_design,
            metrics=[_metric],
        )
        store.save(_result, _name)

    _names = store.runs()["experiment"].to_list()
    _won = [n for n in _names if store.load(n).row(arm="treatment").finding == "better"]
    table = pl.DataFrame({"experiment": [*_names, "onboarding"]}).with_columns(
        launched=pl.col("experiment").is_in(_won)
    )
    table = table.with_columns(units=pl.when("launched").then(20_000))
    table.filter("launched")
    return folder, store, table


@app.cell
def _(store):
    store.load("search ranking").to_frame(detail="full").select(
        "metric", "arm", "control", "control_se", "treatment", "treatment_se"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. What did they do on average?

    `incr.program.record` reads the latest saved run of each experiment in the table.
    """)
    return


@app.cell
def _(incr, store, table):
    record = incr.program.record(store, table, "revenue")
    record
    return (record,)


@app.cell(hide_code=True)
def _(CoefTable, Estimate, Forest, Percent, math, mo, np, pl, record, true_lift):
    _log, _half = (pl.col("lift") + 1).log(), 1.96 * pl.col("log_lift_se")
    measured = record.to_frame().with_columns(
        lower=(_log - _half).exp() - 1,
        upper=(_log + _half).exp() - 1,
        true_lift=pl.col("experiment").replace_strict(true_lift, default=None),
    )
    _included = measured.filter(pl.col("lift").is_not_null())
    average_truth = math.expm1(np.mean(np.log1p(_included["true_lift"].to_numpy())))
    line = next(one for one in record.lines if one.scale == "lift")
    mo.vstack(
        [
            CoefTable(
                measured.to_pandas(),
                rows="experiment",
                direction="neutral",
                columns=[
                    Estimate("Measured lift", "lift", ("lower", "upper"), fmt=Percent(scale=100)),
                    Estimate("True lift", "true_lift", fmt=Percent(scale=100)),
                    Forest("Interval", of="Measured lift", ref=average_truth),
                ],
            ),
            mo.md(f"""
    Dashed: the true average lift. Bars: 95% intervals.
    Across {line.included} experiments the average lift is {line.average:+.2%}
    ({line.average_lower:+.2%} to {line.average_upper:+.2%}). The true average of the same
    experiments, compounded as the record does it, is {average_truth:+.2%}.

    ## 3. What will the next one do, and what did the launches add up to?

    `record.lines` holds the forecast: the chance that the next experiment's true lift is above
    zero, and the range it will lie in. `record.shipped` adds up the launches, in revenue.
    """),
        ]
    )
    return line, measured


@app.cell
def _(line, pl):
    pl.DataFrame([line]).select(pl.col("chance_above_zero", "next_lower", "next_upper").round(3))
    return


@app.cell(hide_code=True)
def _(MEAN, measured, mo, pl, record):
    _counted = measured.filter(
        pl.col("launched") & pl.col("diff").is_not_null() & pl.col("units").is_not_null()
    )
    true_total = MEAN * (_counted["units"] * _counted["true_lift"]).sum()
    _shipped = record.shipped
    totals = pl.DataFrame(
        {
            "total": ["modelled", "units × measured difference", "true"],
            "revenue added": [_shipped.total, _shipped.measured, true_total],
            "lower": [_shipped.lower, None, None],
            "upper": [_shipped.upper, None, None],
        }
    )
    mo.vstack(
        [
            totals.with_columns(pl.col(pl.Float64).round()),
            mo.md(f"""
    {_shipped.counted} of {_shipped.launched} launches are counted. The plain sum misses the true total by
    {_shipped.measured / true_total - 1:+.0%}, the modelled one by {_shipped.total / true_total - 1:+.0%}.
    A change launches because it looked good, so its
    measured effect tends to be too high. The model draws it back towards the average.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(incr, mo, record):
    _out = "\n".join(
        f"- **{one.experiment}**: {incr.explain(one.reason)}"
        for one in record.experiments
        if one.reason is not None
    )
    mo.md(
        "## 4. Which experiments count?\n\nAn experiment the record cannot use stays in "
        f"`record.to_frame()` with its `reason`:\n\n{_out}\n\n"
        "`pricing page` has two treatment arms. Name one with `arm=`:"
    )
    return


@app.cell
def _(incr, pl, store, table):
    by_arm = incr.program.record(store, table, "revenue", arm="treatment")
    by_arm.to_frame().filter(pl.col("experiment") == "pricing page").select(
        "experiment", "lift", "diff", "finding", "launched", "reason"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `before=` gives the record as it stood at a day or a moment: only what was saved before it.
    Here, when half of the results were in:
    """)
    return


@app.cell
def _(COUNT, incr, store, table):
    halfway = store.runs()["saved"][COUNT // 2]
    incr.program.record(store, table, "revenue", before=halfway)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A table that lists an experiment twice would count it twice, so it is refused:
    """)
    return


@app.cell
def _(incr, mo, pl, store, table):
    try:
        incr.program.record(store, pl.concat([table, table.head(1)]), "revenue")
    except incr.IncrementError as error:
        refusal = str(error)
    mo.plain_text(refusal)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Is it one effect?

    `record.estimates()` gives the experiments that may be pooled. `incr.heterogeneity.test` asks whether one effect explains them all.
    """)
    return


@app.cell
def _(incr, record):
    tested = incr.heterogeneity.test(record.estimates())
    tested
    return (tested,)


@app.cell(hide_code=True)
def _(mo, tested):
    _test = next(row for row in tested.rows if row.scale == "lift")
    _top = max((one for one in tested.segments if one.scale == "lift"), key=lambda one: one.effect)
    _says = (
        "the experiments do not share one effect"
        if _test.finding == "differs"
        else "no sign that their effects differ"
    )
    mo.md(f"""
    The finding is `{_test.finding}`: {_says}. The largest measured lift, {_top.effect:+.1%}
    for `{_top.segment}`, is drawn in to {_top.shrunk:+.1%} in `shrunk`, because the largest of
    many estimates is large partly by luck.

    ## The trap: pooling by errors when one arm is small

    Now 100 experiments with **no effect at all**, each with 9,000 control and 1,000 treated
    users and skewed revenue. Pooled once with the two counts, once without:
    """)
    return


@app.cell(hide_code=True)
def _(SEED, np, pl):
    _rng = np.random.default_rng([SEED, 1])
    _c = _rng.lognormal(2.0, 1.2, (100, 9_000))  # a row per experiment
    _t = _rng.lognormal(2.0, 1.2, (100, 1_000))
    _base, _mean = _c.mean(axis=1), _t.mean(axis=1)
    _se_c, _se_t = _c.std(axis=1, ddof=1) / 9_000**0.5, _t.std(axis=1, ddof=1) / 1_000**0.5
    small_arm = pl.DataFrame(
        {
            "experiment": [f"aa {i:03d}" for i in range(1, 101)],
            "lift": _mean / _base - 1,
            "log_lift_se": np.hypot(_se_c / _base, _se_t / _mean),
            "diff": _mean - _base,
            "diff_se": np.hypot(_se_c, _se_t),
            "n_control": 9_000,
            "n_treatment": 1_000,
        }
    )
    return (small_arm,)


@app.cell
def _(incr, pl, small_arm):
    with_counts = incr.heterogeneity.test(small_arm)
    without_counts = incr.heterogeneity.test(small_arm.drop("n_control", "n_treatment"))
    pooled = pl.concat(
        answer.to_frame().select(
            pl.lit(name).alias("weighted by"), "scale", "pooled", "pooled_lower", "pooled_upper"
        )
        for name, answer in (("units", with_counts), ("errors", without_counts))
    )
    pooled
    return pooled, with_counts


@app.cell(hide_code=True)
def _(CoefTable, Estimate, Forest, Percent, mo, pl, pooled, with_counts):
    _lifts = pooled.filter(pl.col("scale") == "lift")
    _note = next(note for note in with_counts.notes if note.code == "pooled_by_units")
    _held = {
        row["weighted by"]: "holds" if row["pooled_lower"] <= 0 <= row["pooled_upper"] else "misses"
        for row in _lifts.iter_rows(named=True)
    }
    mo.vstack(
        [
            CoefTable(
                _lifts.to_pandas(),
                rows="weighted by",
                direction="neutral",
                columns=[
                    Estimate(
                        "Pooled lift",
                        "pooled",
                        ("pooled_lower", "pooled_upper"),
                        fmt=Percent(scale=100),
                    ),
                    Forest("Interval", of="Pooled lift", ref=0.0),
                ],
            ),
            mo.md(f"""
    Dashed: the truth, no effect. Weighted by units the range {_held["units"]} it; weighted by
    errors it {_held["errors"]} it. So give `n_control` and `n_treatment`: the package then
    weights each experiment by its units where one arm is small, and says so: *{_note}*.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To read on: the guide [Track record](https://getincrement.io/docs/guides/track-record/) has
    every column of the record and what leaves an experiment out, and
    [Segments](https://getincrement.io/docs/guides/segments/) has more on the test and its
    shrunk effects.
    """)
    return


if __name__ == "__main__":
    app.run()
