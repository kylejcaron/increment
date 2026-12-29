"""The surrogate index: fitted on past users, scored on a table, kept in a file."""

import json
import math
from dataclasses import replace

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment import moments
from increment.cells import REASONS
from increment.sequential.boundary import Boundary
from increment.surrogate.record import ArmGap, ExperimentGap, IndexCheck
from tests.warehouse_support import connect

HET = incr.heterogeneity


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
    # The file holds the constant's error at the past users' means, and prints it at 0.
    to_means = np.eye(4)
    to_means[0, 1:] = index.means
    expected = to_means @ np.array(covariance) @ to_means.T
    assert np.array(index.covariance) == pytest.approx(expected, rel=1e-9)
    assert index.to_frame()["se"][0] == pytest.approx(math.sqrt(covariance[0][0]), rel=1e-9)


def test_the_units_of_a_column_change_its_weight_alone():
    past = _past(60)
    index = incr.surrogate.fit(past, **FIT)
    cents = past.with_columns(s1=pl.col("s1") * 1e9 + 1e11)

    other = incr.surrogate.fit(cents, **FIT)

    weights = [index.weights[0] / 1e9, *index.weights[1:]]
    assert other.weights == pytest.approx(weights, rel=1e-6)
    assert other.constant == pytest.approx(index.constant - index.weights[0] * 100.0, rel=1e-6)
    # Nor does the origin of a column change the lift's error, however far from 0.
    at = 2.0**30
    rows = []
    for shift in (0.0, at):
        moved = pl.col("s1").round(3) + shift
        fitted = incr.surrogate.fit(past.with_columns(s1=moved), **FIT)
        table = _experiment(400).with_columns(s1=moved)
        rows.append(incr.analyze(table, metrics=[incr.long_term(fitted)], **ARMS).rows[0])
    assert rows[1].log_lift_se == pytest.approx(rows[0].log_lift_se, rel=1e-6)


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
    gaps = pl.when(pl.col("id") == 0).then(None).when(pl.col("id") == 1).then(math.nan)
    holed = past.with_columns(pl.col("s2").cast(pl.Boolean), s1=gaps.otherwise("s1"))
    table = made(holed)

    scored = index.score(table, name="made")

    assert isinstance(scored, ibis.Table) == isinstance(table, ibis.Table)
    if isinstance(scored, ibis.Table):
        scored = scored.order_by("id").to_pyarrow()
    assert type(scored) is type(table) or isinstance(table, ibis.Table)
    z = past.select("s1", "s2", "x").to_numpy()
    expected = index.constant + z @ np.array(index.weights)
    found = scored["made"] if isinstance(scored, pd.DataFrame) else pl.Series(scored["made"])
    gone = found.isna() if isinstance(found, pd.Series) else found.is_null()
    assert gone.to_list() == [True, True] + [False] * 58
    assert found.to_numpy()[2:] == pytest.approx(expected[2:], rel=1e-12)


def test_an_index_file_reads_back_or_says_it_is_stale(tmp_path):
    path = tmp_path / "revenue.index"
    fitted = incr.surrogate.fit(_past(60), **FIT)
    checked = fitted.with_check(incr.surrogate.check(fitted, {"a": _experiment(60)}, **ARMS))
    z = _past(60).select(fitted.columns).to_numpy()
    assert fitted.means == pytest.approx(z.mean(0).tolist(), rel=1e-12)
    assert fitted.spreads == pytest.approx(z.std(0, ddof=1).tolist(), rel=1e-12)
    for index in (checked, incr.surrogate.scored("s1", outcome="y")):
        index.save(path)
        assert incr.load(path) == index

    saved = json.loads(path.read_text())
    path.write_text(json.dumps(saved | {"body": saved["body"] | {"constant": 1, "weights": [2]}}))
    assert incr.load(path).score(pl.DataFrame({"s1": [3]}))["y_index"].to_list() == [7.0]
    path.write_text(json.dumps(saved | {"format": saved["format"] + 1}))
    with pytest.raises(incr.StaleArtifact):
        incr.load(path)
    of_another = json.loads(json.dumps(checked.to_dict())) | {"outcome": "revenue_180d"}
    wrong = [{"weights": []}, {"means": [1.0, 2.0], "spreads": [1.0, 2.0]}, of_another]
    wrong += [{"means": [1.0]}, {"means": [1.0], "spreads": [0.0]}]
    for body in ({"outcome": "y"}, *(saved["body"] | one for one in wrong), [1]):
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
    past = _null_outcome(_past(60))
    past = past.with_columns(s1=pl.when(pl.int_range(pl.len()) != 1).then("s1"))

    index = incr.surrogate.fit(past, **FIT, missing="skip")

    assert (index.units, index.left_out) == (58, 2)
    assert index.weights == incr.surrogate.fit(_past(60)[2:], **FIT).weights


def test_two_past_users_with_a_value_are_enough_for_its_weight():
    past = _past(60).with_columns(s2=pl.int_range(pl.len()).is_in([7, 8]).cast(pl.Int64))

    assert incr.surrogate.fit(past, **FIT).units == 60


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


@pytest.mark.integration
def test_a_long_term_call_that_cannot_be_read_says_how_it_can():
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment(400)

    for data, metrics, route in [
        (table.drop("s1"), [incr.long_term(index)], "data=<the table with a column 's1'>"),
        (_duckdb(table.drop("s1")), [incr.long_term(index)], "data=<the table with a column 's1'>"),
        (table, [index], "metrics=[incr.long_term("),
    ]:
        with pytest.raises(incr.IncrementError) as refused:
            incr.analyze(data, metrics=metrics, **ARMS)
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
    c, t = (
        np.r_[1.0, m - index.means] / (index.constant + m @ np.array(index.weights)) for m in means
    )
    return means[1] - means[0], t - c


@pytest.mark.parametrize("covariate", [None, "x"])
def test_the_row_is_the_scored_columns_with_the_weights_error_added(covariate):
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment()
    # Arms of unequal size, which the covariate is centred by.
    table = table.filter((pl.col("arm") == "c") | (pl.int_range(pl.len()) % 6 == 1))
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


def test_a_long_term_row_takes_no_place_among_the_selections_of_the_others():
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment()
    given = ARMS | {"by": "place"}

    alone = incr.analyze(table, metrics=[incr.mean("x")], **given).rows
    beside = incr.analyze(table, metrics=[incr.mean("x"), incr.long_term(index)], **given).rows

    assert [row for row in beside if row.metric == "x"] == list(alone)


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


def test_a_category_as_covariate_is_sent_to_a_column_of_numbers():
    index = incr.surrogate.fit(_past(), **FIT)
    with pytest.raises(incr.IncrementError) as refused:
        incr.analyze(_experiment(), metrics=[incr.long_term(index, covariate="place")], **ARMS)

    assert (refused.value.code, refused.value.value) == ("unsupported", "place")
    assert "covariate=<a column of numbers>" in refused.value.route


@pytest.mark.parametrize("looks", [False, True], ids=["once", "at a look"])
def test_a_table_by_day_counts_the_users_whose_window_is_over(looks):
    given = ARMS | (LOOKS if looks else {"unit": "user", "exposed": "exposed"})
    index = incr.surrogate.fit(_past(), outcome="y", short_term=["s1", "s2"])
    daily, complete = _by_day()
    metrics = [incr.long_term(index, days=7)]

    days = incr.analyze(daily, metrics=metrics, date="day", **given)
    one = incr.analyze(complete, metrics=[incr.long_term(index)], **given)

    row, whole = days.rows[0], one.rows[0]
    assert (row.n_control, row.n_treatment) == (whole.n_control, whole.n_treatment)
    shown = ("diff", "diff_se", "lift", "log_lift_se")
    if looks:  # a look shows its set, not standard errors
        shown = ("effect", "effect_lower", "effect_upper")
    assert [getattr(row, name) for name in shown] == pytest.approx(
        [getattr(whole, name) for name in shown], rel=1e-9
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


def test_the_furthest_input_is_named():
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment()
    shifted = table.with_columns(s1=pl.col("s1") * 100.0)
    row = incr.analyze(shifted, metrics=[incr.long_term(index)], **ARMS).rows[0]
    assert row.extra["furthest_input"] == "s1" and row.extra["furthest_input_shift"] > 10.0
    near = incr.analyze(table, metrics=[incr.long_term(index)], **ARMS).rows[0]
    assert near.extra["furthest_input_shift"] < 1.0
    scored = incr.long_term(incr.surrogate.scored("s1", outcome="y"))
    assert incr.analyze(table, metrics=[scored], **ARMS).rows[0].extra["furthest_input"] is None

    rows = incr.analyze(table, metrics=[incr.long_term(index)], **ARMS, by="place").rows
    z = _past().select(index.columns).to_numpy()
    control = table.filter(arm="c").group_by("place").agg(pl.col(index.columns).mean())
    for place, *means in control.iter_rows():
        shifts = np.abs(np.array(means) - z.mean(0)) / z.std(0, ddof=1)
        [row] = [one for one in rows if one.segment == place]
        assert row.furthest_input == index.columns[int(shifts.argmax())]
        assert row.furthest_input_shift == pytest.approx(shifts.max(), rel=1e-9)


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


@pytest.mark.parametrize("looks", [False, True], ids=["once", "at a look"])
def test_a_row_is_named_as_its_covariate_without_losing_it(looks):
    index = incr.surrogate.fit(_past(), outcome="y", short_term=["s1", "s2"])
    table = _arrivals(6000)
    given = ARMS | (LOOKS if looks else {})
    named, plain = (
        incr.analyze(
            table, metrics=[incr.long_term(index, name=name, covariate="x")], **given
        ).rows[0]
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
    table = _experiment(400)
    index = index.with_check(incr.surrogate.check(index, {"a": table}, **ARMS))
    # The covariate is an input too, and its gaps count as that input's do: as 0.
    metrics = [incr.long_term(index, covariate="x", missing="zero")]
    metrics += [incr.long_term(replace(index, constant=-1e6, check=None), name="no lift")]
    result = incr.analyze(table, metrics=metrics, **ARMS)
    assert result.rows[1].extra["_users_log_lift_se"] is None

    result.save(tmp_path / "result.json")
    saved = incr.load(tmp_path / "result.json")

    assert list(saved.spec.metrics) == metrics
    assert saved.rows == result.rows


def test_a_saved_summary_loads_with_a_covariate_that_is_also_an_input(tmp_path):
    index = incr.surrogate.fit(_past(), **FIT)
    metrics = [incr.long_term(index, covariate="x")]
    summary = incr.summarize(_experiment(400), metrics=metrics, **ARMS)

    summary.save(tmp_path / "sums.json")
    found = incr.analyze(incr.load(tmp_path / "sums.json"), metrics=metrics, **ARMS)

    assert found.rows == incr.analyze(summary, metrics=metrics, **ARMS).rows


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
    # Neither fewer columns, nor the same ones with `x` from after exposure.
    for fit in ({"short_term": ["s1"], "covariate": ["x"]}, {"short_term": ["s1", "s2", "x"]}):
        other = incr.surrogate.fit(_past(), outcome="y", **fit)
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

    for given in ({}, ARMS | LOOKS):
        with pytest.raises(incr.IncrementError) as refused:
            incr.Spec(metrics=[incr.long_term(index, days=days)], date="day", **given)

        assert (refused.value.code, refused.value.field) == (code, field)
    if code == "unsupported":  # the route: one row per user, without date= and days=
        assert "without date= and days=" in refused.value.route
        metrics, table = [incr.long_term(index)], _arrivals(400)
        assert incr.analyze(table, metrics=metrics, **ARMS, **LOOKS).rows[0].effect


def test_a_gap_in_the_covariate_of_the_row_has_a_route_that_works():
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment(400)
    table = table.with_columns(pre=pl.when(pl.int_range(pl.len()) != 7).then("x"))

    with pytest.raises(incr.IncrementError) as refused:
        incr.analyze(table, metrics=[incr.long_term(index, covariate="pre")], **ARMS)

    assert refused.value.code == "missing_values"
    assert "covariate_missing=" not in refused.value.route
    assert "without covariate=" in refused.value.route


def test_a_long_term_metric_given_a_direction_is_rolled_out_without_a_column():
    index = incr.surrogate.fit(_past(), **FIT)
    metrics = [incr.long_term(index, better="higher")]

    result = incr.analyze(_experiment(), metrics=metrics, **ARMS, by="place")

    assert incr.heterogeneity.rollout(result).rows


def _decided(*metrics, data=None, **given):
    """A long-term call with a plan that can reach a verdict."""
    design = incr.Randomized(allocation={"c": 1, "t": 1})
    table = _experiment(4000) if data is None else data
    return incr.analyze(table, metrics=list(metrics), design=design, **ARMS, **given)


def _unwrapped(result) -> str:
    return " ".join(str(result).split())


@pytest.mark.parametrize(
    "given",
    [
        {},
        {"role": "primary", "better": "higher"},
        {"role": "secondary", "better": "higher"},
        {"role": "guardrail", "better": "higher", "margin_lift": 0.02},
        {"better": "higher"},
    ],
)
def test_a_long_term_row_decides_as_its_scored_column_does_and_only_with_a_role(given):
    index = incr.surrogate.scored("s1", outcome="y")  # weights known: the column is the row

    row = _decided(incr.long_term(index, **given))
    column = _decided(incr.mean("s1", **given))

    if "role" in given:
        assert (row.rows[0].finding, row.decision.verdict) == (
            column.rows[0].finding,
            column.decision.verdict,
        )
    else:
        assert (row.rows[0].finding, row.decision.verdict) == ("reported", "not_evaluated")
    said = incr.explain("verdict_on_prediction")
    assert (said in _unwrapped(row)) == (given.get("role") == "primary")  # alone, it decides
    assert said not in _unwrapped(column)
    if "role" in given:  # every reason of a verdict is still explained
        flat = _experiment(4000, moved=0.0)
        row = _decided(incr.long_term(index, **given), data=flat)
        column = _decided(incr.mean("s1", **given), data=flat)
        for code in column.decision.reasons:
            explained = incr.explain(code).split(".")[0][1:]
            assert explained in _unwrapped(column)
            assert explained in _unwrapped(row)


@pytest.mark.parametrize("role", ["primary", "guardrail"])
def test_one_arm_with_a_verdict_is_said_to_rest_on_a_prediction(role):
    index = incr.surrogate.scored("s1", outcome="y")
    margin = {"margin_lift": 0.02} if role == "guardrail" else {}
    metrics = [incr.long_term(index, role=role, better="higher", **margin)]
    if role == "guardrail":
        metrics.append(incr.mean("s1", name="short", role="primary", better="higher"))
    table = _experiment(4000)
    lone = table.filter(arm="t").head(1).with_columns(arm=pl.lit("u"))
    design = incr.Randomized(allocation={"c": 2000, "t": 2000, "u": 1})

    result = incr.analyze(pl.concat([table, lone]), metrics=metrics, design=design, **ARMS)

    assert result.decision.verdict == "not_evaluated"
    assert result.decision.arms["t"].verdict == "pass"
    assert incr.explain("verdict_on_prediction") in _unwrapped(result)


def test_a_long_term_row_with_a_role_is_selected_with_the_others_of_its_call():
    index = incr.surrogate.scored("s1", outcome="y")
    role = {"role": "secondary", "better": "higher"}
    table = _experiment()

    def rows(metric):
        metrics = [incr.mean("x", **role), metric]
        found = incr.analyze(table, metrics=metrics, **ARMS, by="place").rows
        return [
            (row.metric, row.segment, row.finding, row.selected, row.family_size, row.confidence)
            for row in found
        ]

    assert rows(incr.long_term(index, name="s1", **role)) == rows(incr.mean("s1", **role))


@pytest.mark.parametrize("given", [{}, {"role": "primary", "better": "higher"}])
def test_a_long_term_row_that_cannot_be_tested_is_unavailable_with_its_reason(given):
    index = incr.surrogate.scored("s1", outcome="y")
    design = incr.Randomized(allocation={"c": 1, "t": 1, "u": 1})

    result = incr.analyze(
        _experiment(400), metrics=[incr.long_term(index, **given)], design=design, **ARMS
    )

    row = result.row(arm="u")
    assert (row.finding, row.reason) == ("unavailable", "no_units")


@pytest.mark.parametrize(
    ("role", "other", "passes"),
    [("primary", "s1", True), ("primary", "x", False), ("guardrail", "s1", True)],
)
def test_a_long_and_a_short_metric_decide_together(role, other, passes):
    index = incr.surrogate.scored("s1", outcome="y")
    margin = {"margin_lift": 0.02} if role == "guardrail" else {}
    long_term = incr.long_term(index, role=role, better="higher", **margin)
    short = incr.mean(other, name="short", role="primary", better="higher")

    result = _decided(long_term, short)

    assert (result.decision.verdict == "pass") == passes
    after = _unwrapped(result).split(incr.explain("verdict_on_prediction"), 1)[1]
    named = after.split("arm sizes:")[0].split("primary_")[0]
    assert long_term.name in named and "short" not in named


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
WITHOUT_ROW = "without incr.long_term("
WITHOUT_TREND = "without trend="


@pytest.mark.parametrize(
    ("given", "by_day", "field", "way"),
    [
        (CLUSTERS, False, "cluster", WITHOUT_ROW),
        ({"design": incr.Encouragement(uptake="took")}, False, "design", WITHOUT_ROW),
        ({"design": incr.Encouragement(uptake="took")}, True, "design", WITHOUT_ROW),
        ({"design": incr.Observational(adjust=["x"])}, False, "design", WITHOUT_ROW),
        ({"trend": "cumulative"}, True, "trend", WITHOUT_TREND),
        (
            {"trend": "cumulative", "design": incr.Encouragement(uptake="took")},
            True,
            "trend",
            WITHOUT_TREND,
        ),
    ],
    ids=[
        "clusters",
        "encouragement",
        "encouragement by day",
        "observational",
        "trend",
        "trend beside encouragement",
    ],
)
def test_what_a_long_term_metric_does_not_read_yet_says_so_and_offers_no_other_way(
    given, by_day, field, way
):
    index = incr.surrogate.fit(_past(), outcome="y", short_term=["s1", "s2"])
    dated = {"date": "day", "unit": "user", "exposed": "exposed"} if by_day else {}
    metric = incr.long_term(index, days=7 if by_day else None)

    with pytest.raises(incr.IncrementError) as refused:
        incr.Spec(metrics=[metric], **(ARMS | given | dated))

    assert (refused.value.code, refused.value.field) == ("unsupported", field)
    assert refused.value.route.startswith(way)
    assert "score" not in refused.value.route and "incr.mean" not in refused.value.route


def test_a_switchback_refuses_a_long_term_metric_and_offers_no_other_way():
    index = incr.surrogate.fit(_past(), outcome="y", short_term=["s1", "s2"])
    schedule = incr.switchback.Schedule(
        incr.switchback.Coin(probability=0.5, shared=False, washout=0, observe=1),
        control="control",
    )

    with pytest.raises(incr.IncrementError) as refused:
        incr.Spec(metrics=[incr.long_term(index)], design=schedule)

    assert refused.value.code == "unsupported"
    assert "without incr.long_term(" in refused.value.route
    assert "score" not in refused.value.route and "incr.mean" not in refused.value.route


def test_the_index_own_covariate_may_be_adjusted_for_by_a_design():
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment(400)
    design = incr.Observational(adjust=["x"])

    with pytest.raises(incr.IncrementError) as refused:
        incr.analyze(table, metrics=[incr.long_term(index)], design=design, **ARMS)

    assert (refused.value.code, refused.value.field) == ("unsupported", "design")


@pytest.mark.parametrize(
    "given",
    [{}, {"design": incr.Randomized(cluster="store")}],
    ids=["randomized", "clusters"],
)
@pytest.mark.parametrize("shape", ["list", "bare"])
def test_a_rule_for_the_long_term_row_is_fitted_on_the_scored_column(given, shape):
    index = incr.surrogate.fit(_past(), **FIT)
    row = pl.int_range(pl.len())
    table = _experiment(400).with_columns(store=(row // 4) * 2 + row % 2)  # arms alternate by row
    call = ARMS | given
    long = incr.long_term(index)

    with pytest.raises(incr.IncrementError) as refused:
        incr.targeting.fit(
            table, metrics=[long] if shape == "list" else long, vary_by=["place"], **call
        )

    assert "incr.mean('y_index')" in refused.value.route
    metrics = [incr.mean("y_index")]
    assert incr.targeting.fit(index.score(table), metrics=metrics, vary_by=["place"], **call).rows


def test_a_validation_for_observational_arms_uses_the_scored_column_of_the_long_term_row():
    index = incr.surrogate.fit(_past(), **FIT)
    table = _experiment(400).with_columns(user=pl.int_range(pl.len()))
    call = ARMS | {"design": incr.Observational(adjust=["x"]), "unit": "user"}

    with pytest.raises(incr.IncrementError) as refused:
        incr.targeting.validate(table, metrics=[incr.long_term(index)], vary_by=["place"], **call)

    assert "incr.mean('y_index')" in refused.value.route
    metrics = [incr.mean("y_index")]
    checked = incr.targeting.validate(
        index.score(table), metrics=metrics, vary_by=["place"], **call
    )
    assert len(checked.groups) == 5


@pytest.mark.parametrize(
    "entry, extra",
    [(incr.targeting.validate, {}), (incr.targeting.rule, {"fraction": 0.5})],
    ids=["validate", "rule"],
)
@pytest.mark.parametrize(
    "design",
    [incr.Randomized(cluster="store"), incr.Observational(adjust=["x"])],
    ids=["clusters", "observational"],
)
def test_a_design_the_spec_holds_still_gives_the_scored_route_for_a_long_term_metric(
    entry, extra, design
):
    index = incr.surrogate.fit(_past(), **FIT)
    row = pl.int_range(pl.len())
    table = _experiment(400).with_columns(store=(row // 4) * 2 + row % 2, user=row)
    spec = incr.Spec(design=design, unit="user")

    with pytest.raises(incr.IncrementError) as refused:
        entry(table, spec, metrics=[incr.long_term(index)], vary_by=["place"], **ARMS, **extra)

    assert "incr.mean('y_index')" in refused.value.route


def test_a_call_without_a_metric_is_refused_on_its_date_as_before():
    row = pl.int_range(pl.len())
    table = _experiment(400).with_columns(store=(row // 4) * 2 + row % 2)
    call = ARMS | {"design": incr.Randomized(cluster="store"), "date": "day"}

    with pytest.raises(incr.IncrementError) as refused:
        incr.targeting.fit(table, vary_by=["place"], **call)

    assert refused.value.field == "date"


@pytest.mark.parametrize(
    "entry, extra",
    [(incr.targeting.validate, {}), (incr.targeting.rule, {"fraction": 0.5})],
    ids=["validate", "rule"],
)
@pytest.mark.parametrize(
    "design",
    [incr.Randomized(cluster="store"), incr.Observational(adjust=["x"])],
    ids=["clusters", "observational"],
)
@pytest.mark.parametrize("shape", ["list", "bare"])
def test_a_long_term_metric_the_spec_holds_gets_the_scored_route_when_the_call_gives_the_design(
    entry, extra, design, shape
):
    index = incr.surrogate.fit(_past(), **FIT)
    row = pl.int_range(pl.len())
    table = _experiment(400).with_columns(store=(row // 4) * 2 + row % 2, user=row)
    long = incr.long_term(index)
    spec = incr.Spec(metrics=[long] if shape == "list" else long, unit="user")

    with pytest.raises(incr.IncrementError) as refused:
        entry(table, spec, design=design, vary_by=["place"], **ARMS, **extra)

    assert "incr.mean('y_index')" in refused.value.route


def test_a_mean_beside_a_long_term_metric_is_asked_which_one_is_meant():
    index = incr.surrogate.fit(_past(), **FIT)
    table = _experiment(400)
    metrics = [incr.mean("s1"), incr.long_term(index)]

    with pytest.raises(incr.IncrementError) as refused:
        incr.targeting.fit(table, metrics=metrics, vary_by=["place"], **ARMS)

    assert (refused.value.code, refused.value.field) == ("missing_option", "metric")
    assert incr.targeting.fit(table, metrics=metrics, metric="s1", vary_by=["place"], **ARMS).rows


def test_a_short_term_input_is_no_covariate():
    index = incr.surrogate.fit(_past(), **FIT)

    with pytest.raises(incr.IncrementError) as refused:
        incr.long_term(index, covariate="s1")

    assert (refused.value.code, refused.value.value) == ("conflicting_option", "s1")
    assert "covariate='x'" in refused.value.route
    assert incr.long_term(index, covariate="x").covariates == ("x",)


def test_the_print_of_the_metric_names_the_outcome_and_no_weight():
    index = incr.surrogate.fit(_past(), **FIT)

    shown = repr(incr.long_term(index))

    assert "'y'" in shown
    assert not any(str(weight) in shown for weight in (index.constant, *index.weights))


def _note(result, code):
    (note,) = (note for note in result.notes if note.code == code)
    return note


PLAN = {**ARMS, **LOOKS}


def _arrivals(n: int) -> pl.DataFrame:
    """Users in the order they arrived, control and treatment in turn."""
    return _experiment(n).with_columns(user=pl.int_range(n), exposed=pl.int_range(n))


@pytest.mark.parametrize(
    "made",
    [lambda table: table, pytest.param(_duckdb, marks=pytest.mark.integration)],
    ids=["table", "warehouse"],
)
@pytest.mark.parametrize("given", [{}, {"role": "primary", "better": "higher"}])
def test_a_scored_index_at_a_look_is_its_column_at_a_look(given, made):
    table = _arrivals(400)
    scored = incr.long_term(incr.surrogate.scored("s1", outcome="y"), **given)

    row = incr.analyze(made(table), metrics=[scored], **PLAN).rows[0]
    column = incr.analyze(table, metrics=[incr.mean("s1", **given)], **PLAN).rows[0]

    assert (row.effect, row.effect_lower, row.effect_upper) == pytest.approx(
        (column.effect, column.effect_lower, column.effect_upper), rel=1e-12
    )
    assert row.finding == (column.finding if given else "reported")


def _set_by_hand(index, table, *, expected, level, covariate=None):
    """The lifts a look cannot rule out: the roots of (T - (1 + x) C)^2 = K (users(x) + weights(x)).

    Every unit of `table` is compared. With a covariate, each arm's means are taken at the mean of
    both, by one slope for both arms.
    """
    treated = (table["arm"] == "t").to_numpy()
    arms = (~treated, treated)
    z = table.select(index.columns).to_numpy()
    y = index.constant + z @ np.array(index.weights)
    x = np.zeros(len(table)) if covariate is None else table[covariate].to_numpy()
    n = [arm.sum() for arm in arms]
    moved = [x[arm] - x[arm].mean() for arm in arms]
    spread = sum(m @ m / units**2 for m, units in zip(moved, n, strict=True))
    slopes = np.zeros(z.shape[1])
    if covariate is not None:
        parts = zip(arms, moved, n, strict=True)
        slopes = sum(m @ (z[arm] - z[arm].mean(0)) / units**2 for arm, m, units in parts) / spread
    by = slopes @ np.array(index.weights)
    zc, zt = (z[arm].mean(0) - slopes * (x[arm].mean() - x.mean()) for arm in arms)
    c, t = (index.constant + means @ np.array(index.weights) for means in (zc, zt))
    d = np.r_[0.0, zt - zc]
    a = np.r_[1.0, zc - np.array(index.means)]
    v = np.array(index.covariance)
    k = float(Boundary.tuned(level, expected, len(table)).square(level))

    def outside(lift):
        r = 1.0 + lift
        pull = by * (n[0] + r * n[1]) / len(table)  # the common mean moves with both arms
        users = (y[treated] - pull * x[treated]).var() / n[1]
        users += (r * y[~treated] - pull * x[~treated]).var() / n[0]
        weights = (d - lift * a) @ v @ (d - lift * a)
        return (t - r * c) ** 2 - k * (users + weights)

    at = (-1.0, 0.0, 1.0)
    return tuple(sorted(np.roots(np.polyfit(at, [outside(lift) for lift in at], 2)).real))


def _spread_evenly(table, taken: int):
    """The table with `taken` of the treated, evenly over their arrival: those whose place times the
    golden ratio, less its whole part, is smallest.
    """
    treated = np.flatnonzero((table["arm"] == "t").to_numpy())
    ranks = np.arange(len(treated)) * (math.sqrt(5.0) - 1.0) / 2.0 % 1.0
    left_out = treated[np.argsort(ranks)[taken:]]
    return table.filter(~pl.Series(np.isin(np.arange(len(table)), left_out)))


@pytest.mark.parametrize("case", ["equal arms", "a covariate", "unequal arms"])
def test_a_look_adds_the_weights_error_to_its_set(case):
    index, table, plan, covariate = incr.surrogate.fit(_past(), **FIT), _arrivals(400), PLAN, None
    if case == "a covariate":  # it explains an input and is off balance; a small past
        index = incr.surrogate.fit(_past(300), outcome="y", short_term=["s1", "s2"])
        x = pl.col("x") + 0.3 * (pl.col("arm") == "t")
        table, covariate = table.with_columns(x=x, s1=pl.col("s1") + 2.0 * x), "x"
    if case == "unequal arms":
        past, table = _skewed(300, past=True), _skewed(1200)
        index = incr.surrogate.fit(past, outcome="y", short_term=["s1", "s2"])
        plan = {**PLAN, "design": incr.Randomized(allocation={"c": 1, "t": 3})}
    long_term = incr.long_term(index, covariate=covariate)
    mean = incr.mean("y_index", covariate=covariate)

    result = incr.analyze(table, metrics=[long_term], **plan)
    row = result.rows[0]
    plain = incr.analyze(index.score(table), metrics=[mean], **plan).rows[0]

    compared = table
    if case == "unequal arms":
        taken = _note(result, "skewed_for_looks").details["units_compared"]
        assert taken < (table["arm"] == "t").sum()
        compared = _spread_evenly(table, taken)
    # The set written out a second time, first without the weights' part.
    given = {"expected": 400, "level": 0.05, "covariate": covariate}
    exact = replace(index, covariance=tuple((0.0,) * len(one) for one in index.covariance))
    ends = _set_by_hand(exact, compared, **given)
    assert (plain.effect_lower, plain.effect_upper) == pytest.approx(ends, rel=1e-6)
    ends = _set_by_hand(index, compared, **given)
    assert (row.effect_lower, row.effect_upper) == pytest.approx(ends, rel=1e-6)
    assert row.effect_upper - row.effect_lower > plain.effect_upper - plain.effect_lower


def _skewed(n: int, *, past: bool = False) -> pl.DataFrame:
    """A symmetric input and a heavily skewed one with a large weight; arms of 1 to 3."""
    rng = np.random.default_rng(6 if past else 7)
    s1, s2 = rng.normal(0.0, 1.0, n), rng.lognormal(0.0, 1.0, n)
    inputs = {"s1": s1, "s2": s2}
    if past:
        return pl.DataFrame({"y": s1 + 5.0 * s2 + rng.normal(0.0, 1.0, n), **inputs})
    users = np.arange(n)
    arm = np.where(users % 4 == 0, "c", "t")
    return pl.DataFrame({"user": users, "exposed": users, "arm": arm, **inputs})


def test_unequal_arms_are_levelled_by_the_skewness_of_the_index_and_not_of_its_first_input():
    table = _skewed(1200)
    index = incr.surrogate.fit(_skewed(5000, past=True), outcome="y", short_term=["s1", "s2"])
    plan = {**PLAN, "design": incr.Randomized(allocation={"c": 1, "t": 3})}

    result = incr.analyze(table, metrics=[incr.long_term(index)], **plan)
    held = _note(result, "skewed_for_looks")
    scored = incr.analyze(index.score(table), metrics=[incr.mean("y_index")], **plan)
    column = _note(scored, "skewed_for_looks")

    assert held.details["units_compared"] == column.details["units_compared"]
    assert held.details["skewness"] == pytest.approx(column.details["skewness"], rel=1e-9)


def test_an_index_that_died_in_one_arm_is_told_at_the_first_look():
    index = incr.surrogate.fit(_past(), **FIT)
    index = replace(index, constant=-index.weights[0])  # 0 at s1 = 1 and no s2, not at s1 = 0
    dead = pl.col("arm") == "t"
    table = _arrivals(400).with_columns(
        s1=pl.when(dead).then(1.0).otherwise(1.0 + pl.col("s1") ** 3),  # skewed
        s2=pl.when(dead).then(0.0).otherwise("s2"),
        x=pl.lit(0.0),
    )

    result = incr.analyze(table, metrics=[incr.long_term(index)], **PLAN)
    scored = incr.analyze(index.score(table), metrics=[incr.mean("y_index")], **PLAN)

    _note(result, "no_spread")
    row, plain = result.rows[0], scored.rows[0]
    assert (row.reason, plain.reason) == (None, None)
    assert row.effect == pytest.approx(plain.effect, rel=1e-9) == pytest.approx(-1.0)


def test_a_look_says_what_its_row_rests_on():
    index = incr.surrogate.fit(_past(), **FIT)
    table = _arrivals(400).with_columns(s1=pl.col("s1") * 100.0)
    places = {"place": ["north", "south"]}
    looks = incr.Sequential(method="asymptotic", expected_units=400, segments=places)

    result = incr.analyze(
        table, metrics=[incr.long_term(index)], by="place", **PLAN | {"sequential": looks}
    )

    assert [note.code for note in result.notes].count("not_checked") == 1
    for row in result.rows:
        once = incr.analyze(table, metrics=[incr.long_term(index)], by="place", **ARMS)
        near = once.row(segment=row.segment)
        assert row.furthest_input == near.furthest_input == "s1"
        assert row.furthest_input_shift == pytest.approx(near.furthest_input_shift, rel=1e-9)


def test_a_look_with_no_unit_whose_inputs_are_all_known_says_so_on_every_row():
    index = incr.surrogate.fit(_past(), outcome="y", short_term=["s1", "s2"])
    daily = _by_day()[0].filter(pl.col("day") <= 5)  # no window of 7 days is over
    metrics = [incr.long_term(index, days=7), incr.mean("s1", days=7)]

    result = incr.analyze(daily, metrics=metrics, date="day", **PLAN)

    assert [(row.finding, row.reason) for row in result.rows] == [
        ("unavailable", "too_few_units")
    ] * 2


def test_a_look_at_an_index_below_zero_reads_the_difference():
    index = incr.surrogate.fit(_past().with_columns(y=pl.col("y") - 100.0), **FIT)
    table = _arrivals(400)

    row = incr.analyze(table, metrics=[incr.long_term(index)], **PLAN).rows[0]
    plain = incr.analyze(index.score(table), metrics=[incr.mean("y_index")], **PLAN).rows[0]

    assert (row.scale, plain.scale) == ("diff", "diff")
    assert row.effect == pytest.approx(plain.effect, rel=1e-9)
    assert row.effect_lower < plain.effect_lower < plain.effect_upper < row.effect_upper


def test_a_look_is_continued_with_the_index_it_was_planned_with():
    index, table = incr.surrogate.fit(_past(), **FIT), _arrivals(400)
    first = incr.analyze(table.head(200), metrics=[incr.long_term(index)], **PLAN)
    whole = incr.analyze(table, metrics=[incr.long_term(index)], **PLAN)
    other = incr.long_term(incr.surrogate.fit(_past(seed=3), **FIT))
    changed = replace(first, spec=replace(first.spec, metrics=(other,)))

    assert incr.analyze(table, previous=first).rows == whole.rows
    with pytest.raises(incr.IncrementError) as refused:
        incr.analyze(table, previous=changed)
    assert (refused.value.code, refused.value.field) == ("changed_look", "previous")


def test_the_gap_and_the_level_are_their_formulas():
    index, table = incr.surrogate.fit(_past(), **FIT), _experiment(400)
    check = incr.surrogate.check(index, {"a": table}, **ARMS)
    [arm], [gap] = check.arms, check.experiments

    y = table["y"].to_numpy()
    fitted = index.constant + table.select(index.columns).to_numpy() @ np.array(index.weights)
    treated = (table["arm"] == "t").to_numpy()
    yc, yt, ic, it = y[~treated], y[treated], fitted[~treated], fitted[treated]

    def error(c, t):
        return math.sqrt(c.var(ddof=1) / len(c) + t.var(ddof=1) / len(t))

    uc, ut = yc / yc.mean() - ic / ic.mean(), yt / yt.mean() - it.mean() ** -1 * it
    log = math.log(yt.mean() / yc.mean()) - math.log(it.mean() / ic.mean())
    level = yc.mean() / ic.mean() - 1
    diff = (yt.mean() - yc.mean()) - (it.mean() - ic.mean())
    expected = ExperimentGap(
        "a",
        1,
        len(yc),
        len(yt),
        diff,
        error(yc - ic, yt - it),
        log,
        error(uc, ut),
        level,
        (1 + level) * uc.std(ddof=1) / math.sqrt(len(yc)),
    )
    _same_gap(gap, expected)
    assert (arm.outcome_diff, arm.outcome_diff_se) == pytest.approx(
        (yt.mean() - yc.mean(), error(yc, yt)), rel=1e-9
    )
    assert (arm.index_diff, arm.index_diff_se) == pytest.approx(
        (it.mean() - ic.mean(), error(ic, it)), rel=1e-9
    )
    assert (arm.gap_diff_se, arm.gap_log_se) == pytest.approx(
        (error(yc - ic, yt - it), error(uc, ut)), rel=1e-9
    )
    assert arm.outcome_log == pytest.approx(math.log(yt.mean() / yc.mean()), rel=1e-9)
    assert arm.index_log == pytest.approx(math.log(it.mean() / ic.mean()), rel=1e-9)


def _same_gap(found, expected):
    for name, one, other in zip(found._fields, found, expected, strict=True):
        if isinstance(other, float):
            assert one == pytest.approx(other, rel=1e-9), name
        else:
            assert one == other, name


def test_an_experiments_gap_adds_up_its_treatment_arms():
    index = incr.surrogate.fit(_past(), **FIT)
    two = _experiment(600).with_columns(
        arm=pl.when(pl.col("arm") == "c")
        .then(pl.lit("c"))
        .when(pl.int_range(pl.len()) % 4 == 1)
        .then(pl.lit("t1"))
        .otherwise(pl.lit("t2"))
    )
    merged = two.with_columns(arm=pl.col("arm").replace({"t1": "t", "t2": "t"}))

    split = incr.surrogate.check(index, {"a": two}, **ARMS)
    one_arm = incr.surrogate.check(index, {"a": merged}, **ARMS)
    [whole] = one_arm.experiments

    assert len(split.arms) == 2
    [found] = split.experiments
    _same_gap(found, whole._replace(arms=2))
    # Arms that add up to nothing are still seen: each has a row of its own under the experiment.
    shown = [line.split() for line in repr(split).splitlines() if line.startswith("  t")]
    assert [row[0] for row in shown] == ["t1", "t2"]
    lift = math.expm1(split.arms[0].outcome_log - split.arms[0].index_log)
    assert shown[0][2] == f"{lift:+.1%}"
    assert not [line for line in repr(one_arm).splitlines() if line.startswith("  t")]


@pytest.mark.parametrize("bad", ["one user", "no outcome"])
def test_an_arm_without_an_estimate_stays_with_its_reason(bad):
    index = incr.surrogate.fit(_past(), **FIT)
    table = _experiment(400)
    treated = table.filter(pl.col("arm") == "t")
    if bad == "one user":
        lost = pl.concat([table.filter(pl.col("arm") == "c"), treated.head(1)])
        reason = "too_few_units"
    else:
        lost = table.with_columns(y=pl.when(pl.col("arm") == "c").then("y"))
        reason = "no_values"
    good = {f"e{k}": _experiment(400, seed=k) for k in range(3)}
    given = ARMS | {"missing": "skip", "better": "higher"}
    third = treated.head(1).with_columns(arm=pl.lit("u"), y=pl.lit(1e5))
    named = good | {"lost": lost, "partly": pl.concat([table, third])}

    check = incr.surrogate.check(index, named, **given)

    arms = {(one.experiment, one.arm): one for one in check.arms}
    assert (arms["lost", "t"].reason, arms["partly", "u"].reason) == (reason, "too_few_units")
    assert arms["partly", "t"].reason is None
    assert (arms["lost", "t"].gap_diff_se, arms["lost", "t"].index_call) == (None, "inconclusive")
    gaps = {one.experiment: one for one in check.experiments}
    assert (gaps["lost"].reason, gaps["lost"].diff, gaps["partly"].reason) == (reason, None, None)
    assert gaps["lost"].n_treatment == arms["lost", "t"].n_treatment
    # The lone user of arm "u" is in no figure of its experiment.
    kept = incr.surrogate.check(index, good | {"partly": table}, **given)
    assert gaps["partly"] == kept.experiments[-1] and gaps["partly"].arms == 1
    for scale in ("lift", "diff"):
        assert check.pooled(scale) == kept.pooled(scale)
    shown = repr(check)
    assert "'lost'" in shown and "'partly', arm 'u'" in shown


def test_checks_of_one_index_add_up():
    index = incr.surrogate.fit(_past(), **FIT)
    other = incr.surrogate.fit(_past(), outcome="y", short_term=["s1"], covariate=["x"])
    a, b = _experiment(400), _experiment(400, seed=3)
    one = incr.surrogate.check(index, {"a": a}, **ARMS)
    two = incr.surrogate.check(index, {"b": b}, **ARMS)

    assert one + two == incr.surrogate.check(index, {"a": a, "b": b}, **ARMS)
    # The same index to nine digits: the last ones differ with the machine that fitted it.
    near = replace(index, constant=index.constant * (1 + 1e-12))
    assert near.with_check(one).check == one
    assert incr.surrogate.check(near, {"b": b}, **ARMS) + one
    far = replace(index, weights=(index.weights[0] * (1 + 1e-6), *index.weights[1:]))
    # Every scored column has the constant and weight of another: the outcome tells them apart.
    scored = incr.surrogate.scored("s1", outcome="y")
    later = incr.surrogate.scored("s1", outcome="x")
    of_y = incr.surrogate.check(scored, {"a": a}, **ARMS)
    for wrong, field in [
        (lambda: of_y + incr.surrogate.check(later, {"c": a}, **ARMS), "index"),
        (lambda: later.with_check(of_y), "check"),
        (lambda: one + incr.surrogate.check(other, {"c": a}, **ARMS), "index"),
        (lambda: one + incr.surrogate.check(index, {"c": a}, alpha=0.1, **ARMS), "alpha"),
        (lambda: one + one, "experiments"),
        (lambda: far.with_check(one), "check"),
    ]:
        with pytest.raises(incr.IncrementError) as refused:
            wrong()
        assert (refused.value.code, refused.value.field) == ("conflicting_option", field)


def test_the_index_is_called_as_its_row_would_be():
    index = incr.surrogate.fit(_past(60), **FIT)
    table = _experiment(4000, moved=0.1)  # clear of zero but for the error of the weights
    # The outcome moves too, past the index's columns, so that the two calls differ.
    table = table.with_columns(y=pl.col("y") + 2.0 * (pl.col("arm") == "t"))

    [arm] = incr.surrogate.check(index, {"a": table}, **ARMS).arms

    scored = incr.analyze(index.score(table), metrics=[incr.mean("y_index")], **ARMS)
    row = incr.analyze(table, metrics=[incr.long_term(index)], **ARMS)
    assert scored.rows[0].p_value < 0.05 < row.rows[0].p_value
    assert (arm.outcome_call, arm.index_call) == ("higher", "inconclusive")
    # The check reads both effects two-sided, whatever the spec of the experiments asks.
    for alternative in ("less", "greater"):
        other = incr.surrogate.check(index, {"a": table}, alternative=alternative, **ARMS)
        assert other.arms == (arm,)


def test_the_calls_are_counted_beside_what_chance_would_give():
    calls = [
        ("higher", "higher"),
        ("higher", "higher"),
        ("higher", "inconclusive"),
        ("lower", "lower"),
        ("inconclusive", "inconclusive"),
        ("inconclusive", "inconclusive"),
    ]
    # outcome and index log ratios 1.5 errors apart in the first two arms: beyond at 0.2 alone
    logs = [2.5, 2.5, 1.0, 1.0, 1.0, 1.0]
    arms = tuple(
        ArmGap("e", "t", 1, 1, *[1.0] * 5, log, 1.0, 1.0, 1.0, 1.0, *pair)
        for log, pair in zip(logs, calls, strict=True)
    )
    check = IndexCheck("y", ("s1",), 0.0, (1.0,), 0.2, "higher", arms, ())

    lines = [line.split() for line in repr(check).splitlines()]

    assert ["higher", "2", "0", "1"] in lines
    assert ["lower", "0", "1", "0"] in lines
    assert ["inconclusive", "0", "0", "2"] in lines
    # agreement 5 of 6; by chance (3*2 + 1*1 + 2*3) / 36, each call's share of the outcome's times
    # its share of the index's
    shown = repr(check)
    assert "agree on 83% of arms" in shown and "would on 36%" in shown
    # precision 2 of the 2 the index calls higher; recall 2 of the 3 the outcome calls higher
    assert "precision 100%, recall 67%" in shown
    # by its own call, not the outcome's
    assert "index itself is seen to move in 3 of 6 arms" in shown
    assert "0.8 interval leaves out zero in 2 of 6 arms" in shown
    assert "precision 100%, recall 100%" in repr(replace(check, better="lower"))


def test_no_spread_is_reported_that_chance_explains():
    index = incr.surrogate.fit(_past(), **FIT)
    # One true gap: the outcome stands still and the index moves alike in all twelve.
    named = {f"e{k}": _experiment(1000, seed=20 + k) for k in range(12)}

    check = incr.surrogate.check(index, named, **ARMS)

    for scale in ("lift", "diff"):
        pooled = check.pooled(scale)
        assert pooled.spread > 0 and pooled.q_p_value >= 0.05
    result = incr.analyze(_experiment(), metrics=[incr.long_term(index.with_check(check))], **ARMS)
    [note] = [note for note in result.notes if note.code == "checked"]
    for shown in (repr(check), repr(index.with_check(check)), note.message):
        assert "chance can explain" in shown and "beyond chance" not in shown


def test_the_pooled_gap_is_what_a_table_of_the_gaps_gives():
    index = incr.surrogate.fit(_past(), **FIT)
    named = {f"e{k}": _experiment(1000, seed=k, moved=0.1 * k) for k in range(5)}
    check = incr.surrogate.check(index, named, **ARMS)

    found = HET.test(check.to_frame())

    for row in found.rows:
        pooled = check.pooled(row.scale)
        mean = math.expm1(pooled.mean) if row.scale == "lift" else pooled.mean
        assert (row.pooled, row.p_value, row.spread) == pytest.approx(
            (mean, pooled.q_p_value, pooled.spread), rel=1e-9
        )
    assert [row.scale for row in found.rows] == ["lift", "diff"]
    # The interval is at the check's alpha: Student's t with 4 degrees of freedom.
    wide, narrow = check.pooled(), incr.surrogate.check(index, named, alpha=0.2, **ARMS).pooled()
    ratio = stats.t.ppf(0.9, 4) / stats.t.ppf(0.975, 4)
    assert (narrow.upper - narrow.lower) / (wide.upper - wide.lower) == pytest.approx(ratio)


def _world(k: int, *, unseen: float = 0.0, direct: float = 0.0, n: int = 4000) -> pl.DataFrame:
    """Treatment moves `s1`, by which alone it moves `y`, but for `direct`. An `unseen` cause of
    both is in the history too, and biases the weight fitted on `s1`.
    """
    rng = np.random.default_rng(100 + k)
    u = unseen * rng.normal(0.0, 1.0, n)
    s1, s2 = rng.gamma(2.0, 1.0, n) + u, (rng.random(n) < 0.3).astype(float)
    x = rng.normal(0.0, 1.0, n)
    treated = np.arange(n) % 2 == 1
    moved = 0.15 + 0.025 * k  # a lift of 5 to 15% of a mean near 6
    s1 += moved * treated
    y = 1 + 2 * s1 + 3 * s2 + 0.5 * x + u + rng.normal(0.0, 1.0, n) + direct * treated
    arm = np.where(treated, "t", "c")
    return pl.DataFrame({"arm": arm, "y": y, "s1": s1, "s2": s2, "x": x})


def _checked_world(*, unseen: float = 0.0, direct: float = 0.0) -> incr.surrogate.IndexCheck:
    """Twelve experiments of a world, checked against an index fitted on its past users."""
    past = _world(-4, unseen=unseen, n=20000).filter(pl.col("arm") == "c")
    index = incr.surrogate.fit(past, **FIT)
    named = {f"e{k}": _world(k, unseen=unseen, direct=direct * (-1) ** k) for k in range(12)}
    return incr.surrogate.check(index, named, **ARMS)


def test_a_check_tells_a_valid_index_from_two_that_are_not():
    valid = _checked_world().pooled()
    confounded = _checked_world(unseen=1.0).pooled()
    direct = _checked_world(direct=0.5).pooled()

    assert valid.lower < 0 < valid.upper and valid.q_p_value > 0.05
    assert valid.beyond <= 0.25
    assert confounded.upper < 0 and confounded.beyond > 0.25
    assert direct.q_p_value < 0.05 and direct.beyond > 0.25


@pytest.mark.parametrize("experiments", [12, 2, 1])
def test_a_checked_index_says_so_on_its_row(experiments):
    index = incr.surrogate.fit(_past(), **FIT)
    named = {f"e{k}": _experiment(1000, seed=10 + k) for k in range(experiments)}
    check = incr.surrogate.check(index, named, **ARMS)
    checked = index.with_check(check)
    table = _experiment().with_columns(
        arm=pl.when(pl.int_range(pl.len()) % 3 == 2).then(pl.lit("u")).otherwise("arm")
    )

    result = incr.analyze(table, metrics=[incr.long_term(checked)], **ARMS)

    [note] = [note for note in result.notes if note.code == "checked"]
    assert "not_checked" not in [note.code for note in result.notes]
    pooled = check.pooled("lift")
    few = experiments < 3
    assert (pooled.mean is None, pooled.spread is None, pooled.q_p_value is None) == (few,) * 3
    assert (pooled.lower is None, pooled.upper is None) == (few, few)
    assert note.details == pytest.approx(
        {
            "experiments": experiments,
            "gap": None if few else math.expm1(pooled.mean),
            "spread": pooled.spread,
            "beyond": pooled.beyond,
        }
    )
    assert ("too few" in repr(check)) == few == ("too few" in repr(checked))
    assert ("could be compared" in note.message) == few
    # However few the experiments, the arms beyond their own error are said.
    assert f"; {check.outliers()}; this row's interval includes none of it" in note.message
    assert check.outliers() in repr(checked)


@pytest.mark.parametrize(
    ("given", "field", "followed"),
    [
        ({"metrics": [incr.mean("y")]}, "metrics", {}),
        ({"spec": incr.Spec(metrics=[incr.mean("y")])}, "metrics", {}),
        ({"by": "place"}, "by", {}),
        ({"spec": incr.Spec(by="place")}, "by", {}),
        ({"date": "day"}, "date", {}),
        ({"spec": incr.Spec(date="day", unit="user")}, "date", {}),
        ({"trend": "cumulative", "date": "day", "unit": "user"}, "trend", {"unit": "user"}),
        (
            {
                "unit": "user",
                "exposed": "day",
                "design": incr.Randomized(allocation={"c": 0.5, "t": 0.5}),
                "sequential": incr.Sequential(method="asymptotic", expected_units=400),
            },
            "sequential",
            {"unit": "user"},
        ),
        ({"design": incr.Randomized(cluster="store")}, "cluster", {}),
        (
            {"design": incr.Encouragement(uptake="s2", exclusion="it does nothing else")},
            "design",
            {"design": incr.Randomized()},
        ),
    ],
)
def test_a_check_refuses_what_it_does_not_read(given, field, followed):
    index = incr.surrogate.fit(_past(), **FIT)
    table = _experiment(400).with_columns(
        user=pl.int_range(pl.len()), day=pl.lit(1), store=pl.int_range(pl.len()) // 4
    )

    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(index, {"a": table}, **ARMS, **given)

    code = "conflicting_option" if field == "metrics" else "unsupported"
    assert (refused.value.code, refused.value.field) == (code, field)
    if field == "cluster":  # the route: one row per cluster, averaged
        averaged = pl.col("y", "s1", "s2", "x").mean()
        table = table.group_by("store", "arm", maintain_order=True).agg(averaged)
    assert incr.surrogate.check(index, {"a": table}, **ARMS, **followed).arms[0].reason is None


@pytest.mark.parametrize(
    ("given", "field"),
    [
        ({"index": incr.mean("y")}, "index"),
        ({"experiments": {}}, "experiments"),
        ({"experiments": _experiment(40)}, "experiments"),
        ({"experiments": {2025: _experiment(40)}}, "experiments"),
        ({"missing": "zero"}, "missing"),
    ],
    ids=["no index", "no experiment", "a bare table", "a number for a name", "gaps as zero"],
)
def test_a_check_is_of_an_index_and_of_experiments_by_name(given, field):
    index = incr.surrogate.scored("s1", outcome="y")
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(
            **{"index": index, "experiments": {"a": _experiment(40)}} | ARMS | given
        )

    assert (refused.value.code, refused.value.field) == ("invalid_option", field)
    assert f"{field}=" in refused.value.route


@pytest.mark.parametrize(
    ("made", "code", "followed"),
    [
        (lambda table: table.drop("y"), "unknown_column", None),
        (  # the allocation is of all: with "u" in it, the first would be off its plan
            lambda table: pl.concat([table, table[:200].with_columns(arm=pl.lit("u"))]),
            "undeclared_arm",
            None,
        ),
        (
            lambda table: table.with_columns(y=pl.when(pl.int_range(pl.len()) > 0).then("y")),
            "missing_values",
            {"missing": "skip"},
        ),
    ],
)
def test_a_fault_in_one_experiment_names_it(made, code, followed):
    index = incr.surrogate.fit(_past(), **FIT)
    named = {"good": _experiment(400), "second": made(_experiment(400))}
    design = incr.Randomized(allocation={"c": 1, "t": 1})

    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(index, named, design=design, **ARMS)

    assert refused.value.code == code
    assert "'second'" in str(refused.value)
    assert ("in a call of its own" in refused.value.route) == (code == "undeclared_arm")
    if followed:
        assert "missing='skip'" in refused.value.route
        assert incr.surrogate.check(index, named, **ARMS, **followed)


def test_a_check_keeps_what_reading_an_experiment_had_to_say(tmp_path):
    index = incr.surrogate.fit(_past(), **FIT)
    row = pl.int_range(pl.len())
    gone = ((pl.col("arm") == "t") & (row % 10 < 6)) | (row % 40 == 0)
    holed = _experiment(2000).with_columns(y=pl.when(~gone).then("y"))
    even = incr.Randomized(allocation={"c": 1, "t": 1})
    given = ARMS | {"missing": "skip", "design": even}

    one = incr.surrogate.check(index, {"holed": holed}, **given)
    thinned = _experiment(2000).filter((pl.col("arm") == "c") | (row % 3 == 1))
    both = one + incr.surrogate.check(index, {"again": holed, "thinned": thinned}, **given)

    assert [(note.code, note.details["experiment"]) for note in both.notes] == [
        ("missing_differs_by_arm", "holed"),
        ("missing_differs_by_arm", "again"),
        ("arms_off_plan", "thinned"),
    ]
    assert "note on 'holed': values are missing more often" in repr(both)
    [row] = incr.analyze(
        _experiment(400), metrics=[incr.long_term(index.with_check(both))], **ARMS
    ).notes
    for shown in (row.message, repr(index.with_check(both))):
        assert "3 of 3" in shown
    index.with_check(both).save(tmp_path / "noted.index")
    assert incr.load(tmp_path / "noted.index").check == both


def test_a_gap_with_a_difference_and_no_lift_says_why():
    index = incr.surrogate.fit(_past(), **FIT)
    table = _experiment(400).with_columns(y=pl.col("y") - 100.0)

    check = incr.surrogate.check(index, {"a": table}, **ARMS)

    [arm], [gap] = check.arms, check.experiments
    assert (arm.reason, gap.reason, gap.log) == ("nonpositive_mean", "nonpositive_mean", None)
    assert gap.diff is not None and check.pooled("diff").experiments == 1
    assert REASONS["nonpositive_mean"] in repr(check)
    with pytest.raises(incr.IncrementError) as refused:
        check.pooled("ratio")
    assert (refused.value.code, refused.value.field) == ("invalid_option", "scale")
    # The note's number is of the differences' arms too, as its sentence is.
    checked = index.with_check(check)
    row = incr.analyze(_experiment(400), metrics=[incr.long_term(checked)], **ARMS)
    [note] = [note for note in row.notes if note.code == "checked"]
    assert note.details["beyond"] == check.pooled("diff").beyond is not None
    # An outcome that is next to nothing beside the index still has its gap.
    tiny = _experiment(400).with_columns(y=pl.col("y") * 1e-18)
    [gap] = incr.surrogate.check(index, {"a": tiny}, **ARMS).experiments
    assert gap.log is not None and gap.level == pytest.approx(-1.0)


def test_a_fault_of_one_experiment_alone_is_checked_apart():
    index = incr.surrogate.fit(_past(), **FIT)
    good = _experiment(400)
    shouted = good.with_columns(arm=pl.col("arm").str.to_uppercase())

    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(index, {"good": good, "second": shouted}, **ARMS)

    assert refused.value.route.startswith("control=")
    assert "check this one in a call of its own" in refused.value.route
    apart = incr.surrogate.check(index, {"second": shouted}, arm="arm", control="C")
    both = incr.surrogate.check(index, {"good": good}, **ARMS) + apart
    assert [one.experiment for one in both.experiments] == ["good", "second"]


def test_no_name_of_the_checks_own_reaches_a_refusal():
    index = incr.surrogate.scored("s1", outcome="y")
    huge = _experiment(40).with_columns(y=pl.col("y") * 1e200)

    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(index, {"a": huge}, **ARMS)

    assert refused.value.code == "not_representable"
    assert "gap" not in str(refused.value)
    assert refused.value.value == "y, s1"
    assert "experiments['a']" in refused.value.route


def test_a_refusal_of_one_experiment_keeps_the_names_and_drops_what_a_check_refuses():
    index = incr.surrogate.scored("s1", outcome="gap")
    bare = _experiment(40).to_pandas().assign(measures=1.0)

    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(index, {"a": bare}, **ARMS)
    assert refused.value.value == "gap"
    assert refused.value.route == "experiments['a']=<the table with a column 'gap'>"

    twice = _experiment(40).with_columns(gap=pl.col("y"), user=pl.int_range(pl.len()) // 2)
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(index, {"a": twice}, unit="user", **ARMS)
    assert refused.value.code == "duplicate_units" and "date=" not in refused.value.route


def test_a_past_experiment_that_is_a_summary_is_refused():
    index = incr.surrogate.fit(_past(), **FIT)
    summary = incr.summarize(_experiment(400), metrics=[incr.long_term(index)], **ARMS)

    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(index, {"a": summary}, **ARMS)

    assert refused.value.code == "unsupported"
