"""The surrogate index: fitted on past users, scored on a table, kept in a file."""

import json

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pytest

import increment as incr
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
