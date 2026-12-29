"""The surrogate index: fitted on past users, scored on a table, kept in a file."""

import json
import math
from dataclasses import replace

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pytest

import increment as incr
from increment import moments
from tests.warehouse_support import connect


def _past(n: int = 4000, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    s1, s2, x = rng.gamma(2.0, 1.0, n), (rng.random(n) < 0.3).astype(float), rng.normal(0.0, 1.0, n)
    y = 1.0 + 2.0 * s1 + 3.0 * s2 + 0.5 * x + rng.normal(0.0, 1.0 + s1, n)
    return pl.DataFrame({"y": y, "s1": s1, "s2": s2, "x": x})


FIT = {"outcome": "y", "short_term": ["s1", "s2"], "covariate": ["x"]}


def test_the_weights_are_least_squares_with_errors_that_assume_no_equal_variance():
    # statsmodels: OLS(y, add_constant(Z)).fit(cov_type="HC2"), its params and cov_params().
    params = [1.19688053327536, 1.6085958124666735, 3.27076880650271, 0.4888886564877636]
    covariance = [
        [0.2671249267462325, -0.11581037072461765, -0.28399537774481803, -0.002141833014499799],
        [-0.11581037072461765, 0.09144502704424085, 0.08188113406778995, -0.003872343807083247],
        [-0.28399537774481803, 0.08188113406778996, 1.134204359680501, 0.13609526322753768],
        [-0.0021418330144997947, -0.0038723438070832478, 0.13609526322753768, 0.14228535097032186],
    ]

    index = incr.surrogate.fit(_past(60), **FIT)

    assert [index.constant, *index.weights] == pytest.approx(params, rel=1e-9)
    assert np.array(index.covariance) == pytest.approx(np.array(covariance), rel=1e-9)


def test_the_units_of_a_column_change_its_weight_alone():
    past = _past(60)
    index = incr.surrogate.fit(past, **FIT)
    cents = past.with_columns(s1=pl.col("s1") * 1e9 + 1e11)

    other = incr.surrogate.fit(cents, **FIT)

    weights = [index.weights[0] / 1e9, *index.weights[1:]]
    assert other.weights == pytest.approx(weights, rel=1e-6)
    assert other.constant == pytest.approx(index.constant - index.weights[0] * 100.0, rel=1e-6)


def _duckdb(frame: pl.DataFrame) -> ibis.Table:
    con = connect()
    con.create_table("past", frame.to_arrow())
    return con.table("past")


@pytest.mark.parametrize(
    "made",
    [
        lambda frame: frame,
        lambda frame: frame.to_pandas().set_axis(range(len(frame), 0, -1)),
        lambda frame: frame.to_arrow(),
        pytest.param(_duckdb, marks=pytest.mark.integration),
    ],
    ids=["polars", "pandas", "pyarrow", "duckdb"],
)
def test_scoring_adds_the_index_in_every_library(made):
    past = _past(60).with_columns(id=pl.int_range(60))
    index = incr.surrogate.fit(past, **FIT)
    table = made(past.with_columns(pl.col("s2").cast(pl.Boolean)))

    scored = index.score(table)

    assert isinstance(scored, ibis.Table) == isinstance(table, ibis.Table)
    if isinstance(scored, ibis.Table):
        scored = scored.order_by("id").to_pyarrow()
    assert type(scored) is type(table) or isinstance(table, ibis.Table)
    z = past.select("s1", "s2", "x").to_numpy()
    expected = index.constant + z @ np.array(index.weights)
    found = scored["y_index"].to_numpy()
    assert found == pytest.approx(expected, rel=1e-12)


def test_a_scored_column_is_the_index_itself():
    index = incr.surrogate.scored("s1", outcome="y")

    assert (index.constant, index.weights, index.units) == (0.0, (1.0,), None)
    assert index.covariance == ((0.0, 0.0), (0.0, 0.0))
    past = _past(20)
    assert index.score(past, name="made")["made"].to_list() == past["s1"].to_list()


def test_an_index_file_reads_back_or_says_it_is_stale(tmp_path):
    path = tmp_path / "revenue.index"
    for index in (incr.surrogate.fit(_past(60), **FIT), incr.surrogate.scored("s1", outcome="y")):
        index.save(path)
        assert incr.load(path) == index

    saved = json.loads(path.read_text())
    path.write_text(json.dumps(saved | {"body": saved["body"] | {"constant": 1, "weights": [2]}}))
    assert incr.load(path).score(pl.DataFrame({"s1": [3]}))["y_index"].to_list() == [7.0]
    path.write_text(json.dumps(saved | {"format": saved["format"] + 1}))
    with pytest.raises(incr.StaleArtifact):
        incr.load(path)
    for body in ({"outcome": "y"}, saved["body"] | {"weights": []}, [1]):
        path.write_text(json.dumps(saved | {"body": body}))
        with pytest.raises(incr.InvalidData) as refused:
            incr.load(path)
        assert refused.value.code == "unreadable"


def _null_outcome(past: pl.DataFrame) -> pl.DataFrame:
    return past.with_columns(y=pl.when(pl.int_range(pl.len()) > 0).then("y"))


@pytest.mark.parametrize(
    ("made", "given", "code", "value", "route"),
    [
        (_null_outcome, {}, "missing_values", "y", 'missing="skip"'),
        (
            lambda past: past.with_columns(s3=2 * pl.col("s1")),
            {"short_term": ["s1", "s2", "s3"]},
            "unusable_model",
            "s3",
            "short_term=",
        ),
        (
            lambda past: past.with_columns(s2=pl.lit(0.1)),
            {},
            "unusable_model",
            "s2",
            "short_term=",
        ),
        (
            lambda past: past.with_columns(y=1 + 2 * pl.col("s1")),
            {},
            "unusable_model",
            "y",
            "short_term=",
        ),
        (lambda past: past.head(4), {}, "unusable_model", None, "history="),
        (lambda past: past.with_columns(y=pl.lit(2.0)), {}, "unusable_model", "y", "varies"),
        (
            lambda past: past.with_columns(s2=(pl.int_range(pl.len()) == 7).cast(pl.Int64)),
            {},
            "unusable_model",
            "s2",
            "short_term=",
        ),
        (
            lambda past: past.with_columns(s2=pl.lit("$1,200")),
            {},
            "not_numeric",
            "s2",
            "history=<the table with 's2' as numbers>",
        ),
        (
            lambda past: past.with_columns(s1=pl.lit(float("inf"))),
            {},
            "missing_values",
            "s1",
            "finite value in 's1'",
        ),
        (None, {"short_term": ["s1", 3]}, "invalid_option", 3, "short_term=["),
        (
            lambda past: past.with_columns(s2=pl.when(pl.col("s2") > 0).then(pl.lit("often"))),
            {},
            "not_numeric",
            "s2",
            "0/1 column",
        ),
        (None, {"missing": "zero"}, "invalid_option", "zero", "missing="),
        (lambda past: ibis.memtable(past), {}, "unsupported", None, "to_pyarrow"),
        (lambda past: past.drop("s2"), {}, "unknown_column", "s2", "s2"),
        (None, {"short_term": "s1"}, "invalid_option", "s1", "short_term=["),
        (None, {"short_term": []}, "invalid_option", None, "short_term=["),
        (None, {"covariate": ["s1"]}, "conflicting_option", "s1", "covariate"),
        (None, {"short_term": ["s1", "y"]}, "conflicting_option", "y", "short_term"),
    ],
)
def test_a_history_that_cannot_be_fitted_is_refused(made, given, code, value, route):
    past = _past(60)
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.fit(made(past) if made else past, **FIT | given)

    assert refused.value.code == code
    assert value is None or refused.value.value == value
    assert route in refused.value.route


def test_a_past_user_with_a_gap_is_left_out_when_asked():
    index = incr.surrogate.fit(_null_outcome(_past(60)), **FIT, missing="skip")

    assert (index.units, index.left_out) == (59, 1)
    assert index.weights == incr.surrogate.fit(_past(60)[1:], **FIT).weights


def test_two_past_users_with_a_value_are_enough_for_its_weight():
    past = _past(60).with_columns(s2=pl.int_range(pl.len()).is_in([7, 8]).cast(pl.Int64))

    assert incr.surrogate.fit(past, **FIT).units == 60


@pytest.mark.parametrize(
    "made",
    [
        lambda frame: frame,
        lambda frame: frame.to_pandas(),
        lambda frame: frame.to_arrow(),
        pytest.param(_duckdb, marks=pytest.mark.integration),
    ],
    ids=["polars", "pandas", "pyarrow", "duckdb"],
)
def test_a_user_with_a_gap_gets_no_index(made):
    past = pl.DataFrame({"id": [0, 1, 2], "s1": [1.0, None, float("nan")]})

    scored = incr.surrogate.scored("s1", outcome="y").score(made(past))

    if isinstance(scored, ibis.Table):
        scored = scored.order_by("id").to_pyarrow()
    found = scored["y_index"]
    if isinstance(found, pd.Series):
        assert found.isna().tolist() == [False, True, True]
    else:
        assert pl.Series(found).to_list() == [1.0, None, None]


@pytest.mark.parametrize(
    ("made", "name", "code", "route"),
    [
        (lambda past: past.with_columns(s1=pl.lit("a")), None, "not_numeric", "table="),
        (lambda past: past.with_columns(s1=pl.lit("$1,200")), None, "not_numeric", "table="),
        (lambda past: past, "s1", "conflicting_option", "name="),
    ],
)
def test_a_table_that_cannot_be_scored_is_refused(made, name, code, route):
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.scored("s1", outcome="y").score(made(_past(10)), name=name)

    assert refused.value.code == code
    assert route in refused.value.route


def test_the_tenths_show_a_line_that_does_not_fit():
    rng = np.random.default_rng(2)
    s1 = np.where(np.arange(1000) < 800, 0.0, rng.gamma(2.0, 1.0, 1000))
    y = np.where(s1 > 0, 50 + 10 * s1, 0.0) + rng.normal(0.0, 1.0, 1000)  # a step at 0
    past = pd.DataFrame({"y": y, "s1": s1})

    index = incr.surrogate.fit(past, outcome="y", short_term=["s1"])
    tenths = index.to_frame(of="tenths", backend="pandas")

    assert tenths["users"].tolist() == [800, 100, 100]
    assert tenths["index"][0] - tenths["outcome"][0] > 1.0
    assert "tenths" in repr(index) and "1000 past users" in repr(index)


def test_a_column_that_is_mostly_ones_keeps_its_zeros_apart():
    past = _past(100).with_columns(s2=(pl.int_range(pl.len()) >= 5).cast(pl.Float64))

    index = incr.surrogate.fit(past, outcome="y", short_term=["s2"])

    assert [(one.users, one.mean) for one in index.tenths] == [(5, 0.0), (95, 1.0)]


ARMS = {"arm": "arm", "control": "c"}


def _experiment(n: int = 6000, seed: int = 2, moved: float = 0.3) -> pl.DataFrame:
    past = _past(n, seed)
    treated = np.arange(n) % 2 == 1
    arm = pl.Series(np.where(treated, "t", "c"))
    place = pl.when(pl.col("x") > 0).then(pl.lit("north")).otherwise(pl.lit("south"))
    return past.with_columns(arm=arm, place=place, s1=pl.col("s1") + moved * treated)


def _d_and_g(index, table, covariate):
    """Each input's difference of arm means, and the gradient of the log ratio of the index's."""
    z = table.select(index.columns).to_numpy()
    treated = (table["arm"] == "t").to_numpy()
    arms = (~treated, treated)
    if covariate:
        x = table[covariate].to_numpy()
        top = sum(
            (x[a] - x[a].mean()) @ (z[a] - z[a].mean(0)) / (a.sum() - 1) / a.sum() for a in arms
        )
        theta = top / sum(x[a].var(ddof=1) / a.sum() for a in arms)
        z = z - np.outer(x - x.mean(), theta)
    means = [z[a].mean(0) for a in arms]
    c, t = (np.r_[1.0, m] / (index.constant + m @ np.array(index.weights)) for m in means)
    return means[1] - means[0], t - c


@pytest.mark.parametrize("covariate", [None, "x"])
def test_the_row_is_the_scored_columns_with_the_weights_error_added(covariate):
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment()
    long_term = incr.long_term(index, covariate=covariate)
    mean = incr.mean("y_index", covariate=covariate)
    plain = incr.analyze(index.score(table), metrics=[mean], **ARMS).rows[0]
    d, g = _d_and_g(index, table, covariate)
    v = np.array(index.covariance)
    for data in (table, incr.summarize(table, metrics=[long_term], **ARMS)):
        row = incr.analyze(data, metrics=[long_term], **ARMS).rows[0]
        assert (row.lift, row.diff) == pytest.approx((plain.lift, plain.diff), rel=1e-9)
        added = math.sqrt(d @ v[1:, 1:] @ d), math.sqrt(g @ v @ g)
        assert row.diff_se == pytest.approx(math.hypot(plain.diff_se, added[0]), rel=1e-9)
        assert row.log_lift_se == pytest.approx(math.hypot(plain.log_lift_se, added[1]), rel=1e-9)
        assert (row.method, row.finding, row.role) == ("index", "reported", None)


@pytest.mark.parametrize(
    "given",
    [{"by": "place", "segment_correction": "bonferroni"}, {"alternative": "greater"}],
    ids=["by segment", "one-sided"],
)
def test_the_row_is_tested_as_a_mean_without_a_role_is(given):
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment()

    rows = incr.analyze(table, metrics=[incr.long_term(index)], **ARMS, **given).rows
    scored = incr.analyze(index.score(table), metrics=[incr.mean("y_index")], **ARMS, **given)

    assert [(row.confidence, row.alternative) for row in rows] == [
        (row.confidence, row.alternative) for row in scored.rows
    ]


def test_a_lift_is_withheld_by_its_whole_error():
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment()
    g = _d_and_g(index, table, None)[1]
    scale = 0.36 / (g @ np.array(index.covariance) @ g)  # the weights' log error alone is 0.6
    wide = replace(index, covariance=tuple(map(tuple, scale * np.array(index.covariance))))
    plain = incr.analyze(index.score(table), metrics=[incr.mean("y_index")], **ARMS).rows[0]

    row = incr.analyze(table, metrics=[incr.long_term(wide)], **ARMS).rows[0]

    assert plain.log_lift_se < 0.5
    assert (row.lift, row.reason) == (None, "unreliable_lift")
    assert row.diff is not None


def test_an_index_that_is_not_positive_gives_no_lift():
    index = replace(incr.surrogate.fit(_past(), **FIT), constant=-1e6)

    row = incr.analyze(_experiment(), metrics=[incr.long_term(index)], **ARMS).rows[0]

    assert (row.lift, row.reason) == (None, "nonpositive_mean")
    assert row.diff is not None


@pytest.mark.parametrize("noise", [1, 2**19])
def test_the_sums_of_a_weighted_sum_are_those_of_its_column(noise):
    rng = np.random.default_rng(3)

    def mirrored(size):  # whole numbers with a mean of exactly 0, in the first 300 too
        v = rng.integers(-size, size + 1, 500)
        return np.concatenate([v[:150], -v[:150], v[150:], -v[150:]]).astype(float)

    a, e, x = mirrored(2**18) + 7, mirrored(noise), mirrored(9)  # so every sum is exact
    b = 2 * a + e

    def made(rows):
        held = moments.centred({"a": a[rows], "b": b[rows], "x": x[rows]})
        return moments.weighted(held, "made", [(0, 2.0), (1, -1.0)], 0.5, keep=[2])

    whole, halves = made(slice(None)), made(slice(0, 300)) + made(slice(300, None))
    expected = moments.centred({"made": 0.5 + 2 * a - b, "x": x})
    for found in (whole, halves):
        assert (found.names, found.n) == (("made", "x"), 1000)
        for i in range(2):
            assert moments.mean(found, i) == pytest.approx(moments.mean(expected, i), rel=1e-12)
            for j in range(2):
                assert moments.covariance(found, i, j) == pytest.approx(
                    moments.covariance(expected, i, j), rel=1e-12
                )


@pytest.mark.parametrize("missing", ["refuse", "skip", "zero"])
def test_a_gap_in_an_input_is_the_units_own(missing):
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment(400)
    gap = table.with_columns(s2=pl.when(pl.int_range(pl.len()) != 7).then("s2"))
    metrics = [incr.long_term(index, missing=missing)]

    if missing == "refuse":
        with pytest.raises(incr.IncrementError) as refused:
            incr.analyze(gap, metrics=metrics, **ARMS)
        assert (refused.value.code, refused.value.value) == ("missing_values", "s2")
        return
    row = incr.analyze(gap, metrics=metrics, **ARMS).rows[0]

    if missing == "skip":
        assert row.n_control + row.n_treatment == 399
    else:
        filled = incr.analyze(gap.fill_null(0.0), metrics=metrics, **ARMS).rows[0]
        assert (row.diff, row.diff_se) == pytest.approx((filled.diff, filled.diff_se), rel=1e-9)


def test_a_covariate_that_is_also_an_input_counts_a_gap_as_zero():
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment(400)
    gap = table.with_columns(x=pl.when(pl.int_range(pl.len()) != 7).then("x"))
    metrics = [incr.long_term(index, covariate="x", missing="zero")]

    row = incr.analyze(gap, metrics=metrics, **ARMS).rows[0]

    filled = incr.analyze(gap.fill_null(0.0), metrics=metrics, **ARMS).rows[0]
    assert (row.diff, row.diff_se) == pytest.approx((filled.diff, filled.diff_se), rel=1e-9)


def test_a_table_by_day_counts_the_users_whose_window_is_over():
    index = incr.surrogate.fit(_past(), outcome="y", short_term=["s1", "s2"])
    rng = np.random.default_rng(4)
    users = np.arange(400)
    exposed = users % 10
    user = np.repeat(users, 9)
    day = exposed[user] + np.tile(np.arange(9), 400)  # two days past the window of seven
    daily = pl.DataFrame(
        {
            "user": user,
            "arm": np.where(user % 2, "t", "c"),
            "exposed": exposed[user],
            "day": day,
            "s1": rng.gamma(2.0, 0.2, user.size) + 0.05 * (user % 2),
            "s2": (rng.random(user.size) < 0.1).astype(float),
        }
    ).filter(pl.col("day") <= 11)
    complete = (
        daily.filter(pl.col("exposed") + 6 <= 11, pl.col("day") < pl.col("exposed") + 7)
        .group_by("user", "arm", maintain_order=True)
        .agg(pl.col("s1", "s2").sum())
    )
    metrics = [incr.long_term(index, days=7)]

    days = incr.analyze(daily, metrics=metrics, unit="user", exposed="exposed", date="day", **ARMS)
    one = incr.analyze(complete, metrics=[incr.long_term(index)], **ARMS)

    row, whole = days.rows[0], one.rows[0]
    assert (row.n_control, row.n_treatment) == (whole.n_control, whole.n_treatment)
    assert (row.diff, row.diff_se, row.lift, row.log_lift_se) == pytest.approx(
        (whole.diff, whole.diff_se, whole.lift, whole.log_lift_se), rel=1e-9
    )
    (note,) = (note for note in days.notes if note.code == "window_not_over")
    assert sum(note.details["left_out"].values()) == 400 - complete.height


def test_a_scored_column_is_its_mean_with_a_note():
    table = _experiment()
    metrics = [incr.long_term(incr.surrogate.scored("s1", outcome="y"))]

    result = incr.analyze(table, metrics=metrics, **ARMS)

    row = result.rows[0]
    plain = incr.analyze(table, metrics=[incr.mean("s1")], **ARMS).rows[0]
    assert (row.lift, row.diff, row.diff_se, row.log_lift_se) == pytest.approx(
        (plain.lift, plain.diff, plain.diff_se, plain.log_lift_se), rel=1e-9
    )
    assert {note.code for note in result.notes} >= {"not_checked", "own_model_error_not_counted"}


@pytest.mark.parametrize("given", [{}, {"by": "place"}], ids=["three arms", "by segment"])
def test_a_row_of_an_unchecked_index_says_what_it_rests_on(given):
    index = incr.surrogate.fit(_past(), **FIT)
    table = _experiment().with_columns(
        arm=pl.when(pl.int_range(pl.len()) % 3 == 2).then(pl.lit("u")).otherwise("arm")
    )

    result = incr.analyze(table, metrics=[incr.long_term(index)], **ARMS, **given)

    assert len(result.rows) > 1
    assert [note.code for note in result.notes].count("not_checked") == 1


def test_an_experiment_without_an_input_is_refused():
    index = incr.surrogate.fit(_past(), **FIT)

    with pytest.raises(incr.IncrementError) as refused:
        incr.analyze(_experiment().drop("s2"), metrics=[incr.long_term(index)], **ARMS)

    assert (refused.value.code, refused.value.value) == ("unknown_column", "s2")


def test_the_degrees_of_freedom_join_the_arms_and_the_history():
    index, table = incr.surrogate.fit(_past(60), **FIT), _experiment(200)
    z = table.select(index.columns).to_numpy()
    arms = [z[(table["arm"] == arm).to_numpy()] for arm in ("c", "t")]
    scores = [index.constant + one @ np.array(index.weights) for one in arms]
    d, g = _d_and_g(index, table, None)
    v = np.array(index.covariance)
    history = 60 - 3 - 1

    # Far below zero there is no lift, and the row's `df` is that of the difference.
    for held, scale in ((index, "lift"), (replace(index, constant=-1e6), "diff")):
        row = incr.analyze(table, metrics=[incr.long_term(held)], **ARMS).rows[0]

        share = [s.mean() if scale == "lift" else 1.0 for s in scores]
        parts = [
            (s.var(ddof=1) / len(s) / by**2, len(s) - 1)
            for s, by in zip(scores, share, strict=True)
        ]
        parts.append((g @ v @ g if scale == "lift" else d @ v[1:, 1:] @ d, history))
        df = sum(var for var, _ in parts) ** 2 / sum(var**2 / free for var, free in parts)
        assert (row.scale, row.df) == (scale, pytest.approx(df, rel=1e-9))


def test_a_row_is_named_as_its_covariate_without_losing_it():
    index = incr.surrogate.fit(_past(), outcome="y", short_term=["s1", "s2"])
    table = _experiment()
    named, plain = (
        incr.analyze(table, metrics=[incr.long_term(index, name=name, covariate="x")], **ARMS).rows[
            0
        ]
        for name in ("x", None)
    )

    assert (named.lift, named.diff, named.diff_se) == (plain.lift, plain.diff, plain.diff_se)


@pytest.mark.parametrize("arms", [("c",), ("c", "t")], ids=["control", "both arms"])
def test_an_arm_without_spread_is_judged_as_the_scored_columns_is(arms):
    index = incr.surrogate.fit(_past(), **FIT)
    flat = pl.col("arm").is_in(arms)
    table = _experiment(400).with_columns(
        s1=pl.when(flat).then(1.0 + (pl.col("arm") == "t")).otherwise("s1"),
        s2=pl.when(flat).then(0.0).otherwise("s2"),
        x=pl.when(flat).then(0.0).otherwise("x"),
    )

    row = incr.analyze(table, metrics=[incr.long_term(index)], **ARMS).rows[0]
    plain = incr.analyze(index.score(table), metrics=[incr.mean("y_index")], **ARMS).rows[0]

    assert (row.reason, row.lift, row.diff is None) == (plain.reason, None, plain.diff is None)
    assert plain.lift is None and plain.reason == "zero_variance"


def test_inputs_that_cancel_leave_no_spread():
    for seed in range(50):
        a = np.random.default_rng(seed).normal(3.0, 2.0, 100)
        held = moments.centred({"a": a, "b": 10.0 - a})

        made = moments.weighted(held, "made", [(0, 0.7), (1, 0.7)], 1.0)

        assert moments.covariance(made) == 0.0
    for n in (0, 1):
        held = moments.centred({"a": np.ones(n)})
        assert moments.weighted(held, "made", [(0, 0.7)], 1.0).n == n


def test_a_result_keeps_the_index_it_used(tmp_path):
    index = incr.surrogate.fit(_past(), **FIT)
    # The covariate is an input too, and its gaps count as that input's do: as 0.
    table = _experiment(400)
    metric = incr.long_term(index, covariate="x", missing="zero")
    result = incr.analyze(table, metrics=[metric], **ARMS)

    result.save(tmp_path / "result.json")
    saved = incr.load(tmp_path / "result.json")

    assert saved.spec.metrics[0].index == index
    assert saved.spec.metrics[0] == metric
    assert saved.rows == result.rows


def test_a_result_keeps_a_row_with_no_error_of_its_own_users(tmp_path):
    index = replace(incr.surrogate.fit(_past(), **FIT), constant=-1e6)
    result = incr.analyze(_experiment(), metrics=[incr.long_term(index)], **ARMS)
    assert result.rows[0].extra["_users_log_lift_se"] is None

    result.save(tmp_path / "result.json")

    assert incr.load(tmp_path / "result.json").rows == result.rows


def test_a_summary_answers_any_index_over_its_columns():
    a = incr.surrogate.fit(_past(), **FIT)
    b = incr.surrogate.fit(_past(seed=2), **FIT)
    table = _experiment()
    summary = incr.summarize(table, metrics=[incr.long_term(a)], **ARMS)

    found = incr.analyze(summary, metrics=[incr.long_term(b)], **ARMS).rows[0]

    expected = incr.analyze(table, metrics=[incr.long_term(b)], **ARMS).rows[0]
    assert (found.diff, found.diff_se, found.lift, found.log_lift_se) == pytest.approx(
        (expected.diff, expected.diff_se, expected.lift, expected.log_lift_se), rel=1e-9
    )
    other = incr.surrogate.fit(_past(), outcome="y", short_term=["s1"], covariate=["x"])
    with pytest.raises(incr.IncrementError) as refused:
        incr.analyze(summary, metrics=[incr.long_term(other)], **ARMS)
    assert refused.value.code == "unknown_metric"


@pytest.mark.parametrize(
    ("fit", "code", "field"),
    [
        ({"outcome": "y", "short_term": ["s1", "s2"]}, "missing_option", "days"),
        (FIT, "unsupported", "date"),
    ],
    ids=["no window", "a covariate of its own"],
)
def test_a_table_by_day_needs_the_window(fit, code, field):
    index = incr.surrogate.fit(_past(), **fit)
    days = None if code == "missing_option" else 7

    with pytest.raises(incr.IncrementError) as refused:
        incr.Spec(metrics=[incr.long_term(index, days=days)], date="day")

    assert (refused.value.code, refused.value.field) == (code, field)


def test_statistics_of_one_column_cannot_answer_the_row():
    stats = [{"metric": "y", "arm": arm, "n": 100, "mean": 2.0, "sd": 1.0} for arm in ("c", "t")]
    summary = incr.Summary.from_stats(pl.DataFrame(stats), metrics=[incr.mean("y")])

    with pytest.raises(incr.IncrementError) as refused:
        metrics = [incr.long_term(incr.surrogate.fit(_past(), **FIT))]
        incr.analyze(summary, metrics=metrics, control="c")

    assert refused.value.code == "unknown_metric"


def test_a_gap_in_the_covariate_of_the_row_has_a_route_that_works():
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment(400)
    table = table.with_columns(pre=pl.when(pl.int_range(pl.len()) != 7).then("x"))

    with pytest.raises(incr.IncrementError) as refused:
        incr.analyze(table, metrics=[incr.long_term(index, covariate="pre")], **ARMS)

    assert refused.value.code == "missing_values"
    assert "covariate_missing=" not in refused.value.route
    assert "without covariate=" in refused.value.route


def test_a_rollout_of_the_long_term_row_says_how_to_declare_the_direction():
    index = incr.surrogate.fit(_past(), **FIT)
    table = _experiment()
    result = incr.analyze(table, metrics=[incr.long_term(index)], **ARMS, by="place")

    with pytest.raises(incr.IncrementError) as refused:
        incr.heterogeneity.rollout(result)

    assert refused.value.field == "better"
    assert "incr.mean('y_index', better='higher')" in refused.value.route
    metrics = [incr.mean("y_index", better="higher")]
    scored = incr.analyze(index.score(table), metrics=metrics, **ARMS, by="place")
    assert incr.heterogeneity.rollout(scored).rows


def _by_day(users: int = 400) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Users by day for two days past a window of 7, and by user those whose window is over."""
    rng = np.random.default_rng(4)
    user = np.repeat(np.arange(users), 9)
    exposed = user % 10
    daily = pl.DataFrame(
        {
            "user": user,
            "arm": np.where(user % 2, "t", "c"),
            "store": user // 10 * 2 + user % 2,
            "took": (user % 2 == 1) & (user % 3 > 0),
            "exposed": exposed,
            "day": exposed + np.tile(np.arange(9), users),
            "s1": rng.gamma(2.0, 0.2, user.size) + 0.05 * (user % 2),
            "s2": (rng.random(user.size) < 0.1).astype(float),
        }
    ).filter(pl.col("day") <= 11)
    complete = (
        daily.filter(pl.col("exposed") + 6 <= 11, pl.col("day") < pl.col("exposed") + 7)
        .group_by("user", "arm", "store", "took", "exposed", maintain_order=True)
        .agg(pl.col("s1", "s2").sum())
    )
    return daily, complete


LOOKS = {
    "design": incr.Randomized(allocation={"c": 1, "t": 1}),
    "sequential": incr.Sequential(method="asymptotic", expected_units=400),
    "unit": "user",
    "exposed": "exposed",
}
CLUSTERS = {"design": incr.Randomized(cluster="store")}


@pytest.mark.parametrize(
    ("given", "by_day"),
    [
        (CLUSTERS, False),
        (LOOKS, False),
        ({"design": incr.Encouragement(uptake="took")}, False),
        (LOOKS, True),
    ],
    ids=["clusters", "looks", "encouragement", "looks by day"],
)
def test_the_route_of_a_refusal_gives_the_row(given, by_day):
    index = incr.surrogate.fit(_past(), outcome="y", short_term=["s1", "s2"])
    daily, complete = _by_day()
    dated = {"date": "day", "unit": "user", "exposed": "exposed"} if by_day else {}

    with pytest.raises(incr.IncrementError) as refused:
        metric = incr.long_term(index, days=7 if by_day else None)
        incr.Spec(metrics=[metric], **(ARMS | given | dated))

    route = refused.value.route
    assert "data=index.score(" in route and "incr.mean('y_index')" in route
    assert ("without date=" in route) == by_day
    # What it says: one row per user, scored, under the mean, in the same call without date=.
    call = ARMS | given | ({"unit": "user", "exposed": "exposed"} if by_day else {})
    result = incr.analyze(index.score(complete), metrics=[incr.mean("y_index")], **call)
    (row,) = (r for r in result.rows if r.metric == "y_index" and r.estimand != "late")
    assert row.effect is not None
    if by_day:
        metrics = [incr.long_term(index, days=7)]
        own = incr.analyze(daily, metrics=metrics, **ARMS, **dated).rows[0]
        assert (row.scale, row.effect) == (own.scale, pytest.approx(own.effect, rel=1e-9))


@pytest.mark.parametrize(
    "beside", [{}, {"design": incr.Encouragement(uptake="took")}], ids=["alone", "encouraged"]
)
def test_a_trend_is_refused_first_and_has_no_scored_route(beside):
    index = incr.surrogate.fit(_past(), outcome="y", short_term=["s1", "s2"])
    given = {"date": "day", "exposed": "exposed", "unit": "user", "trend": "cumulative"} | beside

    with pytest.raises(incr.IncrementError) as refused:
        incr.Spec(metrics=[incr.long_term(index, days=7)], **ARMS, **given)

    assert (refused.value.field, refused.value.route) == ("trend", "without trend=")


def test_the_index_own_covariate_may_be_adjusted_for_by_a_design():
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment(400)
    design = incr.Observational(adjust=["x"])

    with pytest.raises(incr.IncrementError) as refused:
        incr.analyze(table, metrics=[incr.long_term(index)], design=design, **ARMS)

    assert (refused.value.code, refused.value.field) == ("unsupported", "design")


def test_a_rule_for_the_long_term_row_is_fitted_on_the_scored_column():
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment(400)

    with pytest.raises(incr.IncrementError) as refused:
        incr.targeting.fit(table, metrics=[incr.long_term(index)], vary_by=["place"], **ARMS)

    assert "incr.mean('y_index')" in refused.value.route
    metrics = [incr.mean("y_index")]
    assert incr.targeting.fit(index.score(table), metrics=metrics, vary_by=["place"], **ARMS).rows


def test_a_short_term_input_is_no_covariate():
    index = incr.surrogate.fit(_past(), **FIT)

    with pytest.raises(incr.IncrementError) as refused:
        incr.long_term(index, covariate="s1")

    assert (refused.value.code, refused.value.value) == ("conflicting_option", "s1")
    assert "covariate='x'" in refused.value.route
    assert incr.long_term(index, covariate="x").covariates == ("x",)


def test_a_summary_of_short_term_inputs_does_not_answer_a_covariate_of_the_index():
    short = incr.surrogate.fit(_past(), outcome="y", short_term=["s1", "s2", "x"])
    own = incr.surrogate.fit(_past(), **FIT)
    summary = incr.summarize(_experiment(), metrics=[incr.long_term(short)], **ARMS)

    with pytest.raises(incr.IncrementError) as refused:
        incr.analyze(summary, metrics=[incr.long_term(own)], **ARMS)

    assert refused.value.code == "unknown_metric"


def test_the_print_of_the_metric_names_the_outcome_and_no_weight():
    index = incr.surrogate.fit(_past(), **FIT)

    shown = repr(incr.long_term(index))

    assert "'y'" in shown
    assert not any(str(weight) in shown for weight in (index.constant, *index.weights))


def test_the_gap_and_the_level_are_their_formulas():
    index = incr.surrogate.fit(_past(), **FIT)
    table = _experiment(400)
    check = incr.surrogate.check(index, {"a": table}, **ARMS)
    [arm], [gap] = check.arms, check.experiments

    z = table.select(index.columns).to_numpy()
    y = table["y"].to_numpy()
    treated = (table["arm"] == "t").to_numpy()
    fitted = index.constant + z @ np.asarray(index.weights)
    residual = y - fitted
    yc, yt, ic, it = y[~treated], y[treated], fitted[~treated], fitted[treated]

    def var_of_mean(v):
        return np.var(v, ddof=1) / len(v)

    def ratio_u(outcome, predicted):
        return outcome / outcome.mean() - predicted / predicted.mean()

    uc, ut = ratio_u(yc, ic), ratio_u(yt, it)
    assert arm.outcome_diff == pytest.approx(yt.mean() - yc.mean(), rel=1e-9)
    assert arm.outcome_diff_se == pytest.approx(
        math.sqrt(var_of_mean(yc) + var_of_mean(yt)), rel=1e-9
    )
    assert arm.index_diff == pytest.approx(it.mean() - ic.mean(), rel=1e-9)
    gap_se = math.sqrt(var_of_mean(residual[~treated]) + var_of_mean(residual[treated]))
    assert arm.gap_diff_se == pytest.approx(gap_se, rel=1e-9)
    assert arm.outcome_log == pytest.approx(math.log(yt.mean() / yc.mean()), rel=1e-9)
    assert arm.gap_log_se == pytest.approx(math.sqrt(var_of_mean(uc) + var_of_mean(ut)), rel=1e-9)
    assert gap.diff == pytest.approx((yt.mean() - yc.mean()) - (it.mean() - ic.mean()), rel=1e-9)
    assert gap.diff_se == pytest.approx(gap_se, rel=1e-9)
    log_gap = math.log(yt.mean() / it.mean()) - math.log(yc.mean() / ic.mean())
    assert gap.log == pytest.approx(log_gap, rel=1e-9)
    level = yc.mean() / ic.mean() - 1
    assert gap.level == pytest.approx(level, rel=1e-9)
    assert gap.level_se == pytest.approx((1 + level) * math.sqrt(var_of_mean(uc)), rel=1e-9)


def test_an_experiments_gap_adds_up_its_treatment_arms():
    index = incr.surrogate.fit(_past(), **FIT)
    table = _experiment(600)
    two = table.with_columns(
        arm=pl.when((pl.col("arm") == "t") & (pl.int_range(pl.len()) % 4 == 1))
        .then(pl.lit("t1"))
        .when(pl.col("arm") == "t")
        .then(pl.lit("t2"))
        .otherwise(pl.col("arm"))
    )
    merged = two.with_columns(
        arm=pl.when(pl.col("arm").is_in(["t1", "t2"])).then(pl.lit("t")).otherwise(pl.col("arm"))
    )

    split = incr.surrogate.check(index, {"a": two}, **ARMS)
    whole = incr.surrogate.check(index, {"a": merged}, **ARMS)

    assert len(split.arms) == 2 and len(split.experiments) == 1
    assert split.experiments[0].arms == 2
    assert split.experiments[0].diff == pytest.approx(whole.experiments[0].diff, rel=1e-9)
    assert split.experiments[0].diff_se == pytest.approx(whole.experiments[0].diff_se, rel=1e-9)
    assert split.experiments[0].log == pytest.approx(whole.experiments[0].log, rel=1e-9)
    assert split.experiments[0].n_treatment == whole.experiments[0].n_treatment


def _arm_gap(outcome: str, index: str):
    from increment.surrogate.past import ArmGap

    return ArmGap("e", "t", 1, 1, *([None] * 10), outcome, index)


def test_the_calls_are_counted_beside_what_chance_would_give():
    from increment.surrogate.past import IndexCheck

    calls = [
        ("higher", "higher"),
        ("higher", "higher"),
        ("higher", "lower"),
        ("lower", "lower"),
        ("inconclusive", "higher"),
        ("inconclusive", "inconclusive"),
    ]
    arms = tuple(_arm_gap(outcome, index) for outcome, index in calls)
    check = IndexCheck(("s1", "s2"), 0.0, (1.0, 2.0), 0.05, "higher", arms, ())

    shown = repr(check)

    # agreement 4 of 6; chance is the sum of each call's share of outcome times its share of index,
    # here (3*3 + 1*2 + 2*1) / 36
    assert "agree on 67%" in shown and "by chance 36%" in shown
    # precision 2 of the 3 arms the index calls higher; recall 2 of the 3 the outcome calls higher
    assert "precision 67%, recall 67%" in shown


def test_checks_of_one_index_add_up_and_refuse_a_mismatch():
    index = incr.surrogate.fit(_past(), **FIT)
    other = incr.surrogate.fit(_past(), outcome="y", short_term=["s1"], covariate=["x"])
    one = incr.surrogate.check(index, {"a": _experiment(400)}, **ARMS)
    two = incr.surrogate.check(index, {"b": _experiment(400, seed=3)}, **ARMS)
    both = incr.surrogate.check(
        index, {"a": _experiment(400), "b": _experiment(400, seed=3)}, **ARMS
    )

    assert one + two == both
    with pytest.raises(incr.IncrementError) as refused:
        one + one
    assert refused.value.code == "conflicting_option"
    with pytest.raises(incr.IncrementError) as refused:
        one + incr.surrogate.check(other, {"c": _experiment(400)}, **ARMS)
    assert refused.value.code == "conflicting_option"
    with pytest.raises(incr.IncrementError) as refused:
        other.with_check(one)
    assert refused.value.code == "conflicting_option"


@pytest.mark.parametrize(
    "given, code",
    [
        ({"by": "place"}, "unsupported"),
        ({"date": "day"}, "unsupported"),
        ({"metrics": []}, "conflicting_option"),
    ],
)
def test_a_check_refuses_what_it_does_not_read(given, code):
    index = incr.surrogate.fit(_past(), **FIT)

    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(index, {"a": _experiment(400)}, **ARMS, **given)

    assert refused.value.code == code


def test_a_fault_in_one_experiment_names_it():
    index = incr.surrogate.fit(_past(), **FIT)
    good, bad = _experiment(400), _experiment(400).drop("y")

    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(index, {"good": good, "bad": bad}, **ARMS)

    assert "bad" in str(refused.value)


def test_a_past_experiment_that_is_a_summary_is_refused():
    index = incr.surrogate.fit(_past(), **FIT)
    summary = incr.summarize(_experiment(400), metrics=[incr.long_term(index)], **ARMS)

    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(index, {"a": summary}, **ARMS)

    assert refused.value.code == "unsupported"


def test_the_pooled_gap_of_identical_experiments_is_their_gap():
    index = incr.surrogate.fit(_past(), **FIT)
    table = _experiment(2000)
    named = {f"e{k}": table for k in range(4)}

    check = incr.surrogate.check(index, named, **ARMS)
    pooled = check.pooled("diff")
    [one, *_] = check.experiments

    assert pooled.experiments == 4
    assert pooled.mean == pytest.approx(one.diff, rel=1e-6)
    assert pooled.spread == pytest.approx(0.0, abs=1e-9)


def test_a_check_of_one_experiment_pools_nothing():
    index = incr.surrogate.fit(_past(), **FIT)

    check = incr.surrogate.check(index, {"a": _experiment(2000)}, **ARMS)

    assert check.pooled("lift").mean is None


def _world(index, kind: str, k: int, n: int = 3000):
    """An experiment whose outcome moves with the index, plus a direct effect unless valid."""
    table = _experiment(n, seed=10 + k, moved=0.3)
    treated = (table["arm"] == "t").to_numpy()
    weight = index.weights[index.columns.index("s1")]
    direct = {"valid": 0.0, "confounded": 0.3}.get(kind, (-1.0) ** k * 0.5)
    shift = (weight * 0.3 + direct) * treated
    return table.with_columns(y=pl.col("y") + pl.Series(shift))


@pytest.mark.slow
def test_a_check_tells_a_valid_index_from_two_that_are_not():
    index = incr.surrogate.fit(_past(20000), **FIT)

    def pooled(kind):
        named = {f"e{k}": _world(index, kind, k) for k in range(12)}
        return incr.surrogate.check(index, named, **ARMS).pooled("lift")

    valid = pooled("valid")
    confounded = pooled("confounded")
    varied = pooled("varied")

    assert valid.lower < 0 < valid.upper and valid.q_p_value > 0.05
    assert confounded.lower > 0
    assert varied.q_p_value < 0.05


def test_a_checked_index_says_so_on_its_row():
    index = incr.surrogate.fit(_past(), **FIT)
    check = incr.surrogate.check(
        index, {f"e{k}": _experiment(2000, seed=k) for k in range(12)}, **ARMS
    )
    table = _experiment().with_columns(
        arm=pl.when(pl.int_range(pl.len()) % 3 == 2).then(pl.lit("u")).otherwise("arm")
    )

    result = incr.analyze(table, metrics=[incr.long_term(index.with_check(check))], **ARMS)

    codes = [note.code for note in result.notes]
    assert codes.count("checked") == 1
    assert "not_checked" not in codes


def test_a_checked_index_round_trips(tmp_path):
    index = incr.surrogate.fit(_past(), **FIT)
    check = incr.surrogate.check(index, {"a": _experiment(600)}, **ARMS)
    checked = index.with_check(check)
    path = tmp_path / "checked.index"

    checked.save(path)

    assert incr.load(path) == checked


@pytest.mark.integration
def test_a_past_experiment_is_read_wherever_it_lies():
    index = incr.surrogate.fit(_past(), **FIT)
    frame = _experiment(600)

    from_frame = incr.surrogate.check(index, {"a": frame}, **ARMS).experiments[0]
    from_table = incr.surrogate.check(index, {"a": _duckdb(frame)}, **ARMS).experiments[0]

    assert from_table.diff == pytest.approx(from_frame.diff, rel=1e-9)
    assert from_table.diff_se == pytest.approx(from_frame.diff_se, rel=1e-9)
    assert from_table.log == pytest.approx(from_frame.log, rel=1e-9)
