"""`covariate=` where whole clusters were assigned: the row and its error, what costs a row, and
that a warehouse gives the same."""

import numpy as np
import polars as pl
import pytest

import increment as incr

from .warehouse_support import connect

STORE = np.repeat(np.arange(8), [3, 2, 4, 3, 2, 3, 3, 4])
USER_Y = np.array(
    [12.0, 11.6, 8.1, 8.9, 10.2, 9.5, 8.6, 14.0, 11.2, 9.5, 10.0, 10.8]
    + [10.3, 7.9, 10.4, 13.8, 14.8, 9.5, 10.2, 9.7, 13.6, 11.6, 11.7, 9.3]
)
USER_X = np.array(
    [5.4, 4.6, 4.0, 4.4, 5.0, 4.9, 5.5, 7.2, 4.7, 3.3, 4.2, 5.2]
    + [3.8, 2.1, 4.8, 6.1, 5.5, 3.3, 4.4, 4.2, 7.1, 5.3, 4.1, 3.6]
)
USER_S = np.array([1, 4, 4, 4, 2, 1, 1, 3, 4, 4, 2, 2, 3, 3, 2, 1, 2, 1, 3, 4, 4, 4, 1, 4.0])
STORES = pl.DataFrame(
    {"arm": np.where(STORE >= 4, "t", "c"), "store": STORE, "y": USER_Y, "x": USER_X, "s": USER_S}
)
BY_STORE = incr.Randomized(cluster="store")
ADJUSTED = incr.mean("y", covariate="x")


def analyze(*metrics, data=STORES, **given):
    call = {"arm": "arm", "control": "c", "design": BY_STORE, **given}
    return incr.analyze(data, metrics=list(metrics), **call)


def test_a_covariate_over_clusters_has_its_cr2_error():
    """R's clubSandwich on the users: `lm(y ~ treat + xc)`, `vcovCR(type = "CR2")` by store and
    `coef_test(test = "Satterthwaite")`, xc the store's mean of x; and for the ratio sandwich's HC2
    of `lm(I(y / s) ~ treat + xc, weights = s)` on the stores' totals."""
    mean, per_s = analyze(ADJUSTED, incr.ratio("y", "s", covariate="x", name="per_s")).rows
    assert (mean.method, mean.df) == ("fieller", pytest.approx(4.11516704835877, rel=1e-9))
    assert (mean.lift_lower, mean.lift_upper) == pytest.approx(
        (-0.0156006504964116, 0.258691162366283), rel=1e-9
    )
    found = (mean.diff, mean.diff_se**2, per_s.diff, per_s.diff_se**2)
    expected = (1.14092621209195, 0.227296705628155, 0.650550854304033, 1.27504429903396)
    assert found == pytest.approx(expected, rel=1e-9)
    assert (mean.control, mean.treatment) == pytest.approx((124.4 / 12, 132.8 / 12), rel=1e-12)
    assert per_s.lift == pytest.approx(0.650550854304033 / 3.69347457284798, rel=1e-9)


def refunded(value):
    return STORES.with_columns(s=pl.when(pl.col("store") == 2).then(value).otherwise("s"))


ALONE = STORES.with_columns(x=pl.when(pl.col("store") == 2).then(7.0).otherwise(0.1))
ARMS = STORES.with_columns(of_arm=(pl.col("arm") == "t").cast(float))


@pytest.mark.parametrize(
    ("metric", "data", "reason"),
    [
        (incr.mean("y", covariate=["x", "of_arm"]), ARMS, "redundant_covariates"),
        (ADJUSTED, ALONE, "high_leverage"),
        (incr.ratio("y", "s", covariate="x"), refunded(-1.0), "nonpositive_denominator"),
        (ADJUSTED, STORES.filter(~pl.col("store").is_in([0, 1])), "too_many_covariates"),
    ],
    ids=[
        "a column of the arm",
        "one store alone",
        "a negative denominator",
        "two stores in an arm",
    ],
)
def test_a_covariate_row_that_cannot_be_had_says_why(metric, data, reason):
    row, plain = analyze(metric, incr.mean("y", name="plain"), data=data).rows
    assert (row.lift, row.reason) == (None, reason)
    assert plain.lift is not None


def test_a_cluster_with_a_numerator_and_no_denominator_keeps_its_row():
    (row,) = analyze(incr.ratio("y", "s", covariate="x"), data=refunded(0.0)).rows
    # The sum over stores of z (total of y - total of s * z'b) is 0.
    weight = np.bincount(STORE, refunded(0.0)["s"])
    mean_x = np.bincount(STORE, USER_X) / np.bincount(STORE)
    centred = mean_x - np.average(mean_x, weights=weight)
    z = np.column_stack([np.ones(8), np.arange(8) >= 4, centred])
    b = np.linalg.solve(z.T @ (weight[:, None] * z), z.T @ np.bincount(STORE, USER_Y))
    assert row.lift == pytest.approx(b[1] / b[0], rel=1e-9)


@pytest.mark.parametrize(
    ("column", "rule"),
    [
        (pl.lit(0.1), "refuse"),
        (pl.when(pl.int_range(pl.len()) % 7 == 0).then(None).otherwise(1e8 + 0.1), "mean"),
    ],
    ids=["one value", "gaps among large equal values"],
)
def test_a_covariate_with_one_value_in_every_cluster_is_left_out(column, rule):
    data = STORES.with_columns(flat=column)
    metric = incr.mean("y", covariate="flat", covariate_missing=rule)
    adjusted, plain = analyze(metric, data=data), analyze(incr.mean("y"), data=data)
    assert adjusted.rows[0].lift_lower == plain.rows[0].lift_lower
    assert "constant_covariate" in {note.code for note in adjusted.notes}


def drawn(stores=10, users=15, seed=3):
    rng = np.random.default_rng(seed)
    store = np.repeat(np.arange(2 * stores), rng.integers(2, users, 2 * stores))
    level = rng.normal(size=2 * stores)[store]
    x = 5.0 + level + rng.normal(size=len(store))
    y = 10.0 + level + x + rng.normal(size=len(store))
    arm = np.where(store < stores, "c", "t")
    region = np.where(store % 2, "north", "south")
    table = {"user": np.arange(len(store)), "arm": arm, "store": store, "region": region}
    return pl.DataFrame(table | {"x": x, "y": y})


def test_a_segments_row_is_that_segment_read_alone():
    data = drawn()
    split = analyze(ADJUSTED, data=data, by="region", segment_correction="none").rows
    for row in split:
        (alone,) = analyze(ADJUSTED, data=data.filter(region=row.segment)).rows
        assert (row.lift, row.diff_se, row.df) == pytest.approx(
            (alone.lift, alone.diff_se, alone.df), rel=1e-9
        )


def test_a_covariate_that_differs_between_the_arms_is_noted():
    data = drawn()
    moved = data.with_columns(x=pl.col("x") + pl.when(pl.col("arm") == "t").then(9).otherwise(0))
    codes = [{note.code for note in analyze(ADJUSTED, data=one).notes} for one in (data, moved)]
    assert ["covariate_imbalance" in found for found in codes] == [False, True]


@pytest.mark.integration
def test_a_warehouse_gives_what_the_dataframe_gives():
    data = drawn().with_columns(
        x=pl.when(pl.col("user") % 11 == 0).then(None).otherwise("x"),
        z=pl.col("user") % 5,
        w=pl.col("user") % 3 + 1,
    )
    con = connect()
    table = con.create_table("stores", data.to_arrow())
    metrics = [
        incr.mean("y", covariate="x", covariate_missing="mean"),
        incr.ratio("y", "w", covariate="z", name="per_w"),
    ]
    given = {"unit": "user", "by": "region"}
    found = analyze(*metrics, data=table, **given).rows
    for row, other in zip(found, analyze(*metrics, data=data, **given).rows, strict=True):
        assert (row.lift, row.lift_lower, row.diff_se) == pytest.approx(
            (other.lift, other.lift_lower, other.diff_se), rel=1e-9
        )


@pytest.mark.parametrize(
    ("ask", "field"),
    [
        (lambda: analyze(ADJUSTED, data=STORES.with_columns(x=pl.lit("eu"))), "covariate"),
        (
            lambda: incr.summarize(
                STORES, metrics=[ADJUSTED], arm="arm", control="c", design=BY_STORE
            ),
            "metrics",
        ),
        (
            lambda: incr.Baseline.from_data(STORES, ADJUSTED, arm="arm", design=BY_STORE),
            "covariate",
        ),
        (
            lambda: incr.sample_size(
                incr.Baseline.mean(10.0, 2.0, cluster_size=20, icc=0.1),
                lift=0.1,
                spec=incr.Spec(metrics=[ADJUSTED], design=BY_STORE),
            ),
            "covariate",
        ),
    ],
    ids=["a category", "a summary", "a pilot", "a typed baseline"],
)
def test_what_a_covariate_over_clusters_does_not_serve_is_refused(ask, field):
    with pytest.raises(incr.Unsupported) as refused:
        ask()
    assert refused.value.field == field and refused.value.route


def test_a_gap_with_no_rule_offers_the_fills_that_clusters_take():
    gapped = STORES.with_columns(x=pl.when(pl.int_range(pl.len()) == 5).then(None).otherwise("x"))
    with pytest.raises(incr.IncrementError) as refused:
        analyze(ADJUSTED, data=gapped)
    assert "'indicator'" not in refused.value.route
    assert "covariate_missing='mean'" in refused.value.route
