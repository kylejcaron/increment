"""What a user notices of `covariate=` when whole clusters were assigned: the row and its error, what
costs a row, and the notes."""

import json

import numpy as np
import polars as pl
import pytest

import increment as incr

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


def analyze(*metrics, data=STORES, **given):
    call = {"arm": "arm", "control": "c", "design": BY_STORE, **given}
    return incr.analyze(data, metrics=list(metrics), **call)


def test_one_covariate_gives_the_lifts_of_its_cr2_error():
    """R's clubSandwich on the users: `lm(y ~ treat + xc)`, `vcovCR(type = "CR2")` by store and
    `coef_test(test = "Satterthwaite")`, xc the store's mean of x; and for the ratio sandwich's HC2
    of `lm(I(y / s) ~ treat + xc, weights = s)` on the stores' totals."""
    mean, kept, per_s = analyze(
        incr.mean("y", covariate="x"),
        incr.mean(
            "y", covariate="x", name="kept", role="guardrail", better="higher", margin_diff=1.0
        ),
        incr.ratio("y", "s", covariate="x", name="per_s"),
    ).rows
    assert (mean.method, mean.df) == ("fieller", pytest.approx(4.11516704835877, rel=1e-9))
    assert (mean.lift_lower, mean.lift_upper) == pytest.approx(
        (-0.0156006504964116, 0.258691162366283), rel=1e-9
    )
    found = (mean.diff, mean.diff_se**2, per_s.diff, per_s.diff_se**2)
    expected = (1.14092621209195, 0.227296705628155, 0.650550854304033, 1.27504429903396)
    assert found == pytest.approx(expected, rel=1e-9)
    # The arms as they are: the mean of control's users and of treatment's.
    assert (mean.control, mean.treatment) == pytest.approx((124.4 / 12, 132.8 / 12), rel=1e-12)
    # Tested on its difference, it names the regression, not Welch's test.
    assert (kept.method, kept.df) == ("regression", pytest.approx(4.11516704835877, rel=1e-9))
    assert per_s.lift == pytest.approx(0.650550854304033 / 3.69347457284798, rel=1e-9)
    assert (per_s.control, per_s.treatment, per_s.reason) == (
        None,
        None,
        "unsupported_construction",
    )


@pytest.mark.parametrize(
    ("metric", "data", "field"),
    [
        (incr.mean("y", covariate="x", covariate_missing="indicator"), STORES, "covariate_missing"),
        (incr.mean("y", covariate="land"), STORES.with_columns(land=pl.lit("eu")), "covariate"),
    ],
)
def test_a_gap_marked_or_a_category_with_whole_clusters_is_refused(metric, data, field):
    with pytest.raises(incr.Unsupported) as refused:
        analyze(metric, data=data)
    assert refused.value.field == field and "covariate" in refused.value.route


def test_a_cluster_with_a_numerator_and_no_denominator_keeps_its_row():
    none_in_one = STORES.with_columns(s=pl.when(pl.col("store") == 2).then(0.0).otherwise("s"))
    metrics = incr.ratio("y", "s", name="plain"), incr.ratio("y", "s", covariate="x")
    plain, adjusted = analyze(*metrics, data=none_in_one).rows
    assert plain.p_value is not None and adjusted.p_value is not None  # a row, not a reason alone
    # The sum over stores of z (total of y - total of s * z'b) is 0.
    weight = np.bincount(STORE, none_in_one["s"])
    mean_x = np.bincount(STORE, USER_X) / np.bincount(STORE)
    treated = np.arange(8) >= 4
    z = np.column_stack([np.ones(8), treated, mean_x - np.average(mean_x, weights=weight)])
    b = np.linalg.solve(z.T @ (weight[:, None] * z), z.T @ np.bincount(STORE, USER_Y))
    assert adjusted.lift == pytest.approx(b[1] / b[0], rel=1e-9)


def test_stores_that_a_covariate_explains_exactly_show_a_lift_without_error():
    level = pl.when(pl.col("arm") == "t").then(2.2).otherwise(2.0)
    exact = STORES.with_columns(x=pl.col("store") ** 2.0, y=level + pl.col("store") ** 2.0)
    (row,) = analyze(incr.mean("y", covariate="x"), data=exact).rows
    assert row.diff == pytest.approx(0.2) and row.lift_lower is None
    assert row.reason == "zero_relative_variance"


def test_one_store_that_alone_has_another_covariate_costs_the_row():
    alone = STORES.with_columns(x=pl.when(pl.col("store") == 2).then(7.0).otherwise(0.1))
    (row,) = analyze(incr.mean("y", covariate="x"), data=alone).rows
    assert (row.lift, row.reason) == (None, "high_leverage")


def test_a_cluster_with_a_denominator_below_zero_costs_the_covariate_row_with_a_reason():
    refunded = STORES.with_columns(s=pl.when(pl.col("store") == 2).then(-1.0).otherwise("s"))
    (row,) = analyze(incr.ratio("y", "s", covariate="x"), data=refunded).rows
    assert (row.lift, row.reason) == (None, "nonpositive_denominator")


def test_a_gap_under_the_default_rule_offers_the_fills_that_clusters_take():
    gapped = STORES.with_columns(x=pl.when(pl.int_range(pl.len()) == 5).then(None).otherwise("x"))
    with pytest.raises(incr.IncrementError) as refused:
        analyze(incr.mean("y", covariate="x"), data=gapped)
    assert "'indicator'" not in refused.value.route
    for rule in ("mean", "zero"):
        assert f"covariate_missing='{rule}'" in refused.value.route
        (row,) = analyze(incr.mean("y", covariate="x", covariate_missing=rule), data=gapped).rows
        assert row.lift is not None


def drawn(per_arm, arms=("c", "t"), users=20, seed=0, **columns):
    """Stores of users whose covariate predicts their value; `columns` adds one per user."""
    rng = np.random.default_rng(seed)
    count = per_arm if isinstance(per_arm, tuple) else (per_arm,) * len(arms)
    arm = np.repeat(np.repeat(arms, count), users)
    store = np.repeat(np.arange(sum(count)), users)
    level = rng.normal(0.0, 1.0, sum(count))[store]
    x = 5.0 + level + rng.normal(0.0, 1.0, len(store))
    table = {"arm": arm, "store": store, "x": x, "y": 10.0 + level + x + rng.normal(0, 1, len(x))}
    return pl.DataFrame(table | {name: make(store, rng) for name, make in columns.items()})


def test_a_covariate_with_one_mean_in_every_store_adjusts_nothing_and_one_of_the_arm_costs_the_row():
    around = {2: [4.0, 6.0], 3: [4.0, 5.0, 6.0], 4: [4.0, 6.0, 4.0, 6.0]}  # each store's mean is 5
    flat = STORES.with_columns(
        flat=pl.Series([v for size in [3, 2, 4, 3, 2, 3, 3, 4] for v in around[size]]),
        of_arm=(pl.col("arm") == "t").cast(float),
    )
    adjusted = analyze(incr.mean("y", covariate="flat"), data=flat)
    assert adjusted.rows[0].lift == analyze(incr.mean("y"), data=flat).rows[0].lift
    assert "constant_covariate" in {note.code for note in adjusted.notes}
    copied = flat.with_columns(again=pl.col("x"))
    for columns in (["x", "of_arm"], ["x", "again"]):
        (row,) = analyze(incr.mean("y", covariate=columns), data=copied).rows
        assert (row.lift, row.reason) == (None, "redundant_covariates")


def test_too_few_stores_for_the_columns_cost_that_row_alone():
    data = drawn((5, 5, 2), arms=("c", "a", "b"), z=lambda store, rng: rng.normal(size=len(store)))
    rows = analyze(incr.mean("y", covariate="x"), incr.mean("y", name="plain"), data=data).rows
    found = {(row.metric, row.arm): row for row in rows}
    assert found["y", "b"].reason == "too_many_covariates" and found["y", "b"].lift is None
    assert found["y", "a"].lift_lower is not None and found["plain", "b"].lift_lower is not None
    noise = {name: lambda store, rng: rng.normal(size=len(store)) for name in ("z", "w")}
    three = analyze(incr.mean("y", covariate=["x", "z", "w"]), data=drawn(3, **noise)).rows
    assert three[0].reason == "too_many_covariates"  # 6 stores, 3 columns: 7 are needed


def uneven(seed=0, stores=20):
    """Stores of very different sizes: how many of a store's equal values are added is what decides
    the last bit of its mean."""
    rng = np.random.default_rng(seed)
    store = np.repeat(np.arange(stores), rng.integers(1, 90, stores))
    arm = np.where(store % 2, "t", "c")
    y = rng.normal(10.0, 3.0, stores)[store] + rng.normal(0.0, 2.0, len(store))
    region = np.where(store < stores // 2, "north", "south")
    return pl.DataFrame({"arm": arm, "store": store, "y": y, "region": region, "d": 1.0})


@pytest.mark.parametrize(
    ("column", "rule", "by"),
    [
        (pl.lit(0.1), "refuse", None),
        (pl.when(pl.col("region") == "north").then(19.99).otherwise(5.49), "refuse", "region"),
        (pl.when(pl.int_range(pl.len()) % 7 == 0).then(None).otherwise(0.1), "mean", None),
    ],
    ids=["one value", "one price a region", "gaps among equal values"],
)
def test_a_covariate_that_is_the_same_in_every_cluster_is_left_out(column, rule, by):
    data = uneven().with_columns(price=column)
    metric = incr.mean("y", covariate="price", covariate_missing=rule)
    given = {"data": data, "by": by, "segment_correction": "none" if by else None}
    adjusted, plain = analyze(metric, **given), analyze(incr.mean("y"), **given)
    shown = ("lift", "lift_lower", "lift_upper", "p_value", "reason")
    for row, other in zip(adjusted.rows, plain.rows, strict=True):
        assert [getattr(row, name) for name in shown] == [getattr(other, name) for name in shown]
    assert "constant_covariate" in {note.code for note in adjusted.notes}


def test_a_covariate_that_differs_only_where_the_denominator_is_zero_is_left_out():
    empty = pl.col("store") == 2
    data = uneven().with_columns(
        d=pl.when(empty).then(0.0).otherwise("d"), price=pl.when(empty).then(7.0).otherwise(0.1)
    )
    adjusted = analyze(incr.ratio("y", "d", covariate="price"), data=data)
    plain = analyze(incr.ratio("y", "d"), data=data)
    assert adjusted.rows[0].lift_lower == plain.rows[0].lift_lower
    assert "constant_covariate" in {note.code for note in adjusted.notes}


def test_the_row_does_not_depend_on_the_order_or_the_names_of_the_clusters():
    data = uneven(4, stores=40)
    noise = np.random.default_rng(4).normal(0.0, 1.0, len(data))
    data = data.with_columns(x=pl.col("y") * 0.7 + pl.Series(noise))
    metric, shown = incr.mean("y", covariate="x"), ("lift", "lift_lower", "lift_upper", "df")
    first = analyze(metric, data=data).rows[0]
    for seed in range(5):
        renamed = np.random.default_rng(seed).permutation(40)[data["store"].to_numpy()]
        other = data.with_columns(store=pl.Series(renamed)).sample(
            fraction=1.0, shuffle=True, seed=seed
        )
        (row,) = analyze(metric, data=other).rows
        assert [getattr(row, name) for name in shown] == [getattr(first, name) for name in shown]


@pytest.mark.parametrize("scale", [100.0, 1e-12])
def test_the_row_does_not_depend_on_the_units_of_the_metric_or_the_covariate(scale):
    metric = incr.mean("y", covariate="x")
    (row,) = analyze(metric, data=STORES.with_columns(pl.col("x", "y") * scale)).rows
    expected = analyze(metric).rows[0].lift_lower
    assert row.lift_lower == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("rule", ["refuse", "mean"])
def test_sizing_with_whole_clusters_refuses_a_covariate(rule):
    metric = incr.mean("y", covariate="x", covariate_missing=rule)
    plain = incr.Baseline.from_data(STORES, incr.mean("y"), design=BY_STORE)
    spec = incr.Spec(metrics=[metric], design=BY_STORE)
    for call in (
        lambda: incr.Baseline.from_data(STORES, metric, design=BY_STORE),
        lambda: incr.sample_size(plain, spec, lift=0.05),
    ):
        with pytest.raises(incr.Unsupported) as refused:
            call()
        assert (refused.value.field, "covariate=" in refused.value.route) == ("covariate", True)


def test_a_clustered_summary_keeps_its_clusters_for_every_metric_of_the_call():
    rng = np.random.default_rng(5)
    data = drawn(6).with_columns(region=pl.Series(rng.choice(["north", "south"], 12 * 20)))
    for metric in (incr.mean("y"), incr.mean("y", covariate="x")):
        summary = incr.summarize(
            data, metrics=[metric], arm="arm", control="c", by="region", design=BY_STORE
        )
        found = incr.analyze(summary, metrics=[metric], by="region")
        with pytest.raises(incr.IncrementError) as refused:
            incr.heterogeneity.test(found)
        assert refused.value.field == "by"
    summary = incr.summarize(
        data, metrics=[incr.mean("y")], arm="arm", control="c", design=BY_STORE
    )
    with pytest.raises(incr.IncrementError) as refused:
        incr.analyze(summary, metrics=[incr.mean("y", prior="normal")])
    assert refused.value.field == "prior"


def test_few_stores_in_one_arm_or_one_segment_are_noted_as_today():
    beside = analyze(incr.mean("y", covariate="x"), data=drawn((4, 40)))
    assert beside.rows[0].lift_lower is not None
    assert "few_clusters" not in {note.code for note in beside.notes}  # 44 in both arms
    north = pl.when(pl.col("store") % 10 < 3).then(pl.lit("north")).otherwise(pl.lit("south"))
    split = analyze(
        incr.mean("y", covariate="x"), data=drawn(10).with_columns(region=north), by="region"
    )
    (note,) = [note for note in split.notes if note.code == "few_clusters"]
    assert "north" in note.details["clusters"]  # one note for the segments, as today
    assert "adjusted_small_arm" not in {note.code for note in split.notes}


def test_a_segments_covariate_row_is_that_segment_read_alone():
    data = drawn(6).with_columns(
        store=(pl.col("store") * 7 % 12).cast(pl.String),  # the whole table numbers them otherwise
        region=pl.when(pl.int_range(pl.len()) % 3 == 0)
        .then(pl.lit("one"))
        .otherwise(pl.lit("two")),
    )
    metric = incr.mean("y", covariate="x")
    split = analyze(metric, data=data, by="region", segment_correction="none")
    (row,) = [one for one in split.rows if one.segment == "one"]
    alone = analyze(
        metric,
        data=data.filter(pl.col("region") == "one").sample(fraction=1.0, shuffle=True, seed=3),
    )
    shown = ("lift", "lift_lower", "lift_upper", "df", "p_value")
    assert [getattr(row, name) for name in shown] == [
        getattr(alone.rows[0], name) for name in shown
    ]


def test_a_covariate_that_differs_between_the_arms_is_noted_and_a_balanced_one_is_not():
    metric = incr.mean("y", covariate="x")
    apart = drawn(12).with_columns(
        x=pl.col("x") + pl.when(pl.col("arm") == "t").then(3.0).otherwise(0.0)
    )
    (note,) = [
        one for one in analyze(metric, data=apart).notes if one.code == "covariate_imbalance"
    ]
    assert note.details["covariates"] == ["x"]
    assert "covariate_imbalance" not in {one.code for one in analyze(metric, data=drawn(12)).notes}


@pytest.mark.parametrize(("stores", "chance"), [((7, 7), 2 / 3432), ((10, 4), 1 / 1001)])
def test_every_treated_store_lacking_a_covariate_is_noted_at_its_exact_chance(stores, chance):
    """Arms of one size have a mirror that is as far apart."""
    data = drawn(stores, users=4).with_columns(
        gappy=pl.when(pl.col("arm") == "t").then(None).otherwise("x")
    )
    result = analyze(incr.mean("y", covariate="gappy", covariate_missing="mean"), data=data)
    (note,) = [one for one in result.notes if one.code == "covariate_gaps_differ_by_arm"]
    assert note.details["p_value"] == pytest.approx(chance, rel=1e-9)


def test_a_file_without_a_covariate_holds_no_cluster_rows(tmp_path):
    plain = incr.summarize(
        STORES, metrics=[incr.mean("y")], arm="arm", control="c", design=BY_STORE
    )
    plain.save(tmp_path / "plain.json")
    assert "by_cluster" not in (tmp_path / "plain.json").read_text()


def saved(data, path):
    """What a summary of one covariate metric writes, as text."""
    metrics = [incr.mean("y", covariate="x")]
    made = incr.summarize(data, metrics=metrics, arm="arm", control="c", design=BY_STORE)
    made.save(path)
    return path.read_text()


def test_a_saved_summary_does_not_follow_the_order_or_the_names_of_the_clusters(tmp_path):
    renamed = STORES.with_columns(store=7 - pl.col("store")).reverse()
    assert saved(STORES, tmp_path / "one") == saved(renamed, tmp_path / "other")


def test_a_clustered_summary_with_a_covariate_no_unit_has_loads_and_says_so(tmp_path):
    unseen = STORES.with_columns(gone=pl.lit(None, dtype=pl.Float64))
    metrics = [incr.mean("y", covariate="gone", covariate_missing="mean")]
    made = incr.summarize(unseen, metrics=metrics, arm="arm", control="c", design=BY_STORE)
    made.save(tmp_path / "made")
    (row,) = incr.analyze(incr.load(tmp_path / "made"), control="c").rows
    assert (row.lift, row.reason) == (None, "missing_covariate")


@pytest.mark.parametrize("edit", ["no value", "another value", "no rows"])
def test_a_file_whose_cluster_rows_do_not_fit_its_sums_is_refused(tmp_path, edit):
    path = tmp_path / "summary.json"
    text = json.loads(saved(STORES, path))
    _, sums = text["body"]["moments"][0]
    row = sums["by_cluster"]["values"][0]
    if edit == "no rows":
        del sums["by_cluster"]
    else:
        row[1] = None if edit == "no value" else row[1] + 1.0
    path.write_text(json.dumps(text))
    with pytest.raises(incr.InvalidData):
        incr.load(path)
