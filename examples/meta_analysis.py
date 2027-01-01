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
    # What does a year of experiments say together?

    Reading saved experiments together is a meta-analysis. It answers four things that a single
    experiment cannot: our win rate, the total programme effect corrected for the winner's curse,
    priors for the next experiment, and which kinds of change work best. The data is simulated,
    so the truth is known. The package never sees it.

    The year has eight experiments of each of four `kind`s, on revenue per user. A change
    launched where its finding was `better`, and one experiment in the table was never saved.
    """)
    return


@app.cell
def _():
    SEED = 7
    return (SEED,)


@app.cell(hide_code=True)
def _(SEED, np, pl):
    USERS, MEAN = 20_000, 10.0  # per experiment; control's true revenue per user
    KINDS = {"pricing page": 0.03, "checkout": 0.005, "onboarding": 0.005, "search": 0.005}

    def simulate(rng, lift, users):
        """One row per user, whose revenue is lognormal; treatment's is lifted by `lift`."""
        arm = rng.choice(["control", "treatment"], users)
        revenue = rng.lognormal(np.log(MEAN) - 0.5, 1.0, users)
        return pl.DataFrame(
            {
                "user_id": np.arange(users),
                "variant": arm,
                "revenue": np.where(arm == "treatment", revenue * (1 + lift), revenue),
            }
        )

    _rng = np.random.default_rng(SEED)
    experiments, kinds, true_lift = {}, {}, {}
    for _kind, _average in KINDS.items():
        for _number in range(1, 9):
            _name = f"{_kind} {_number}"
            kinds[_name] = _kind
            true_lift[_name] = float(_rng.normal(_average, 0.015))
            experiments[_name] = simulate(_rng, true_lift[_name], USERS)
    new_lift = float(_rng.normal(0.005, 0.015))
    new_users = simulate(_rng, new_lift, 4_000)  # the next experiment, a smaller one
    return KINDS, MEAN, experiments, kinds, new_lift, new_users, true_lift


@app.cell
def _(Path, experiments, incr, tempfile):
    folder = tempfile.TemporaryDirectory()
    store = incr.Store(Path(folder.name) / "results")
    revenue = {
        "arm": "variant",
        "control": "control",
        "unit": "user_id",
        "design": incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
    }
    for _name, _users in experiments.items():
        _metric = incr.mean("revenue", better="higher")
        store.save(incr.analyze(_users, **revenue, metrics=[_metric]), _name)
    return folder, revenue, store


@app.cell
def _(kinds, pl, store):
    _won = [name for name in kinds if store.load(name).row().finding == "better"]
    table = pl.DataFrame(
        {"experiment": [*kinds, "search 9"], "kind": [*kinds.values(), "search"]}
    ).with_columns(launched=pl.col("experiment").is_in(_won))
    table = table.with_columns(units=pl.when("launched").then(100_000))
    table.filter("launched")
    return (table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. What's our win rate?

    `incr.program.record` reads the saved results. Each line counts the `wins` among the
    experiments `judged`.
    """)
    return


@app.cell
def _(incr, store, table):
    record = incr.program.record(store, table, "revenue")
    record
    return (record,)


@app.cell(hide_code=True)
def _(mo, np, record, true_lift):
    line = next(one for one in record.lines if one.scale == "lift")
    _helps = np.mean([lift > 0 for lift in true_lift.values()])
    mo.md(f"""
    **We win {line.wins / line.judged:.0%} of the time** ({line.wins} of {line.judged}). The
    model's chance that the next experiment's true effect is above zero is
    {line.chance_above_zero:.0%}, and in truth {_helps:.0%} of these changes raise revenue.

    A win needs an effect large enough to be found, so the win rate is lower than the share of
    changes that help.

    ## 2. What was the total programme effect?

    `record.shipped` multiplies each launch's difference by its `units` and adds them up.
    """)
    return (line,)


@app.cell
def _(MEAN, pl, record, true_lift):
    launches = record.to_frame().filter("launched")
    launches = launches.with_columns(
        true_diff=MEAN * pl.col("experiment").replace_strict(true_lift, default=None)
    )
    launches.select("experiment", pl.col("diff", "corrected", "true_diff").round(3))
    return (launches,)


@app.cell(hide_code=True)
def _(launches, line, mo, np, pl, record, true_lift):
    _lifts = np.array(list(true_lift.values()))
    _inside = np.mean((_lifts >= line.next_lower) & (_lifts <= line.next_upper))
    _shipped = record.shipped
    _truth = (launches["units"] * launches["true_diff"]).sum()
    totals = pl.DataFrame(
        {
            "total": ["plain sum of measured differences", "modelled", "true"],
            "revenue added": [_shipped.measured, _shipped.total, _truth],
            "lower": [None, _shipped.lower, None],
            "upper": [None, _shipped.upper, None],
        }
    )
    _compare = "above" if _shipped.measured > _truth else "below"
    mo.vstack(
        [
            totals.with_columns(pl.col(pl.Float64).round()),
            mo.md(f"""
    This is the **winner's curse**. We launch the experiments that looked best, so their measured
    effects tend to run high: the plain sum is {abs(_shipped.measured / _truth - 1):.0%}
    {_compare} the truth. The model pulls each launch back towards what is usual (`corrected`,
    above), and its total is the one to report.

    ## 3. What priors should we set for the next experiment?

    The record forecasts a true lift between {line.next_lower:+.1%} and {line.next_upper:+.1%},
    with a chance of 95%, and above zero with a chance of {line.chance_above_zero:.0%}. Of the
    true lifts of the year, which run from {_lifts.min():+.1%} to {_lifts.max():+.1%},
    {_inside:.0%} lie in that range.

    The same past is a **prior** for the next analysis. `incr.heterogeneity.test` gives the
    pooled lift and the `spread` of the true effects between experiments, and
    `incr.bayes.Normal` takes the two.
    """),
        ]
    )
    return


@app.cell
def _(incr, new_users, pl, record, revenue):
    tested = incr.heterogeneity.test(record.estimates())
    year = next(row for row in tested.rows if row.scale == "lift")
    # The spread is of log lifts; times 1 + lift it is of lifts. A spread of 0 says noise explains
    # the year: then take half the smallest lift you believe in.
    prior = incr.bayes.Normal(year.pooled, max((1 + year.pooled) * year.spread, 0.005))
    next_result = incr.analyze(
        new_users, **revenue, metrics=[incr.mean("revenue", better="higher", prior=prior)]
    )
    next_result.to_frame(detail="full").select(
        pl.col("lift", "posterior", "posterior_lower", "posterior_upper", "chance_better").round(3)
    )
    return next_result, prior


@app.cell(hide_code=True)
def _(mo, new_lift, next_result, prior):
    _row = next_result.row()
    mo.md(f"""
    The prior is `Normal({prior.mean:.3f}, {prior.sd:.3f})`: it comes from the year, not from a
    guess. The new experiment measured {_row.lift:+.1%}; with the prior we believe
    {_row.posterior:+.1%}, closer to what is usual. Its true lift is {new_lift:+.1%}.

    ## 4. Which kinds of change work best?

    One record for each kind, from the same store:
    """)
    return


@app.cell
def _(KINDS, incr, pl, store, table):
    by_kind = {
        kind: incr.program.record(store, table.filter(pl.col("kind") == kind), "revenue")
        for kind in KINDS
    }
    averages = pl.concat(
        pl.DataFrame([found.lines[0]]).select(  # the first line is on lifts
            pl.lit(kind).alias("kind"),
            pl.col("average", "average_lower", "average_upper").round(4),
        )
        for kind, found in by_kind.items()
    )
    averages
    return averages, by_kind


@app.cell(hide_code=True)
def _(
    CoefTable, Estimate, Forest, Percent, averages, by_kind, kinds, line, math, mo, np, true_lift
):
    _truth = {
        kind: math.expm1(
            np.mean([math.log1p(lift) for name, lift in true_lift.items() if kinds[name] == kind])
        )
        for kind in by_kind
    }
    _rows = averages.with_columns(truth=averages["kind"].replace_strict(_truth))
    _best, *_rest = _rows.sort("average", descending=True).iter_rows(named=True)
    _rival = max(row["average_upper"] for row in _rest)
    _says = "clears" if _best["average_lower"] > _rival else "still overlaps"
    mo.vstack(
        [
            CoefTable(
                _rows.to_pandas(),
                rows="kind",
                direction="neutral",
                columns=[
                    Estimate(
                        "Average lift",
                        "average",
                        ("average_lower", "average_upper"),
                        fmt=Percent(scale=100),
                    ),
                    Estimate("True average", "truth", fmt=Percent(scale=100)),
                    Forest("Interval", of="Average lift", ref=line.average),
                ],
            ),
            mo.md(f"""
    Dashed: the average of all experiments. **{_best["kind"].capitalize()} changes** did best,
    and their range {_says} the others'. Take care: the best of several kinds tends to look
    better than it is, the more so with few experiments each. Each record says so itself, in the note
    `few_experiments`: with fewer than ten experiments, the average is noisy.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What the record leaves out

    To read on: [Track record](https://getincrement.io/docs/guides/track-record/),
    [Priors](https://getincrement.io/docs/guides/priors/) and
    [Segments](https://getincrement.io/docs/guides/segments/).

    An experiment it cannot read is left out, with its `reason`:
    """)
    return


@app.cell
def _(pl, record):
    record.to_frame().filter(pl.col("reason").is_not_null()).select("experiment", "reason")
    return


if __name__ == "__main__":
    app.run()
