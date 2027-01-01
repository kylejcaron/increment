"""What a user notices of `covariate=` when whole clusters were assigned: the row and its error, what
costs a row, and the notes. The numbers are R's, as in tests/test_compare.py."""

import json
import math
import warnings

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment import least_squares

from .test_compare import STORE, USER_S, USER_X, USER_Y

STORES = pl.DataFrame(
    {"arm": np.where(STORE >= 4, "t", "c"), "store": STORE, "y": USER_Y, "x": USER_X, "s": USER_S}
)
BY_STORE = incr.Randomized(cluster="store")


def analyze(*metrics, data=STORES, **given):
    call = {"arm": "arm", "control": "c", "design": BY_STORE, **given}
    return incr.analyze(data, metrics=list(metrics), **call)


def test_one_covariate_gives_the_lifts_of_its_cr2_error():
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
    for metric in (incr.ratio("y", "s"), incr.ratio("y", "s", covariate="x")):
        (row,) = analyze(metric, data=none_in_one).rows
        assert row.lift is not None and row.p_value is not None  # a row, not a reason alone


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
    unseen = flat.with_columns(gone=pl.lit(None, dtype=pl.Float64))
    (row,) = analyze(incr.mean("y", covariate="gone", covariate_missing="mean"), data=unseen).rows
    assert (row.lift, row.reason) == (None, "missing_covariate")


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


def test_a_covariate_of_tiny_values_adjusts_as_the_same_one_of_ordinary_size():
    data, metric = drawn(6), incr.mean("y", covariate="x")
    (tiny,) = analyze(metric, data=data.with_columns(x=pl.col("x") * 1e-170)).rows
    expected = analyze(metric, data=data).rows[0].lift_lower
    assert tiny.reason is None and tiny.lift_lower == pytest.approx(expected, rel=1e-9)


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


def test_more_gaps_in_treated_stores_are_noted():
    rng = np.random.default_rng(4)
    shares = np.r_[rng.uniform(0.0, 0.2, 20), rng.uniform(0.2, 0.4, 20)]
    data = drawn(20, users=20)
    gone = rng.random(len(data)) < shares[data["store"].to_numpy()]
    data = data.with_columns(gappy=pl.Series(np.where(gone, None, data["x"].to_numpy())))
    result = analyze(incr.mean("y", covariate="gappy", covariate_missing="mean"), data=data)
    codes = {"covariate_filled", "covariate_gaps_differ_by_arm"}
    (note,) = [note for note in result.notes if note.code in codes]
    by_store = pl.DataFrame({"store": data["store"], "gone": gone}).group_by("store")
    lacking = by_store.agg(pl.col("gone").mean()).sort("store")["gone"].to_numpy()
    expected = stats.ttest_ind(lacking[20:], lacking[:20], equal_var=False).pvalue
    assert note.code == "covariate_gaps_differ_by_arm"
    assert note.details["p_value"] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(("stores", "chance"), [((7, 7), 2 / 3432), ((10, 4), 1 / 1001)])
def test_every_treated_store_lacking_a_covariate_is_noted_at_its_exact_chance(stores, chance):
    """Arms of one size have a mirror that is as far apart."""
    data = drawn(stores, users=4).with_columns(
        gappy=pl.when(pl.col("arm") == "t").then(None).otherwise("x")
    )
    result = analyze(incr.mean("y", covariate="gappy", covariate_missing="mean"), data=data)
    (note,) = [one for one in result.notes if one.code == "covariate_gaps_differ_by_arm"]
    assert note.details["p_value"] == pytest.approx(chance, rel=1e-9)


def test_a_gap_note_counts_every_unit_of_a_store_whatever_its_outcome_from_a_table_and_a_summary():
    data = drawn(20, users=10, seed=3).with_columns(
        y=pl.when((pl.col("arm") == "t") & (pl.int_range(pl.len()).over("store") == 9))
        .then(None)
        .otherwise("y"),
        gappy=pl.when(
            (pl.col("arm") == "t") & (pl.int_range(pl.len()).over("store") < pl.col("store") % 10)
        )
        .then(None)
        .otherwise("x"),
    )
    metric = incr.mean("y", missing="zero", covariate="gappy", covariate_missing="mean")
    shares = (
        data.with_columns(gone=pl.col("gappy").is_null())
        .group_by("store", "arm")
        .agg(pl.col("gone").mean())
        .sort("store")
    )
    treated = shares.filter(pl.col("arm") == "t")["gone"].to_numpy()
    control = shares.filter(pl.col("arm") == "c")["gone"].to_numpy()
    expected = stats.ttest_ind(treated, control, equal_var=False).pvalue
    summary = incr.summarize(data, metrics=[metric], arm="arm", control="c", design=BY_STORE)
    (table_note,) = [
        one
        for one in analyze(metric, data=data).notes
        if one.code == "covariate_gaps_differ_by_arm"
    ]
    (summary_note,) = [
        one
        for one in incr.analyze(summary, metrics=[metric]).notes
        if one.code == "covariate_gaps_differ_by_arm"
    ]
    assert table_note.details["p_value"] == pytest.approx(expected, rel=1e-9)
    assert summary_note.details["p_value"] == pytest.approx(expected, rel=1e-9)


def test_a_ratio_gap_note_keeps_the_same_units_from_a_table_and_a_summary():
    data = drawn(20, users=10, seed=3).with_columns(
        y=pl.when(pl.int_range(pl.len()).over("store") == 8).then(None).otherwise("y"),
        s=pl.when((pl.col("arm") == "t") & (pl.int_range(pl.len()).over("store") == 9))
        .then(None)
        .otherwise(2.0),
        gappy=pl.when(
            ((pl.col("arm") == "t") & (pl.int_range(pl.len()).over("store") < pl.col("store") % 10))
            | (
                (pl.col("arm") == "c")
                & (pl.int_range(pl.len()).over("store") < pl.col("store") % 3)
            )
        )
        .then(None)
        .otherwise("x"),
    )
    metric = incr.ratio("y", "s", missing="skip", covariate="gappy", covariate_missing="mean")
    summary = incr.summarize(data, metrics=[metric], arm="arm", control="c", design=BY_STORE)
    (table_note,) = [
        one
        for one in analyze(metric, data=data).notes
        if one.code == "covariate_gaps_differ_by_arm"
    ]
    (summary_note,) = [
        one
        for one in incr.analyze(summary, metrics=[metric]).notes
        if one.code == "covariate_gaps_differ_by_arm"
    ]
    assert table_note.details["p_value"] == pytest.approx(summary_note.details["p_value"], rel=1e-9)


def _saved_summary(data, path):
    metrics = [incr.mean("y", covariate="x")]
    incr.summarize(data, metrics=metrics, arm="arm", control="c", design=BY_STORE).save(path)
    return json.loads(path.read_text())


def test_a_file_without_a_covariate_holds_no_cluster_rows(tmp_path):
    plain = incr.summarize(
        STORES, metrics=[incr.mean("y")], arm="arm", control="c", design=BY_STORE
    )
    plain.save(tmp_path / "plain.json")
    assert "by_cluster" not in (tmp_path / "plain.json").read_text()


def test_a_summary_of_clusters_lists_its_rows_in_the_order_of_their_values(tmp_path):
    metrics = [incr.mean("y", covariate="x")]
    one = incr.summarize(STORES, metrics=metrics, arm="arm", control="c", design=BY_STORE)
    one.save(tmp_path / "one.json")
    for seed in (1, 2, 3):
        shuffled = STORES.sample(fraction=1.0, shuffle=True, seed=seed)
        other = incr.summarize(shuffled, metrics=metrics, arm="arm", control="c", design=BY_STORE)
        assert one == other
        other.save(tmp_path / f"other{seed}.json")
        assert (tmp_path / "one.json").read_text() == (tmp_path / f"other{seed}.json").read_text()
    rows = _cluster_values(json.loads((tmp_path / "one.json").read_text())["body"])
    assert rows == sorted(rows)


def test_a_clustered_summary_with_a_covariate_no_unit_has_loads_and_says_so(tmp_path):
    unseen = STORES.with_columns(gone=pl.lit(None, dtype=pl.Float64))
    metrics = [incr.mean("y", covariate="gone", covariate_missing="mean")]
    made = incr.summarize(unseen, metrics=metrics, arm="arm", control="c", design=BY_STORE)
    made.save(tmp_path / "made")
    (row,) = incr.analyze(incr.load(tmp_path / "made"), control="c").rows
    assert (row.lift, row.reason) == (None, "missing_covariate")


def test_adding_clustered_summaries_in_either_order_gives_the_same_answer(tmp_path):
    metrics = [incr.mean("y", covariate="x")]
    given = {"metrics": metrics, "arm": "arm", "control": "c", "design": BY_STORE}
    half = STORES.height // 2
    first = incr.summarize(STORES.head(half), **given)
    second = incr.summarize(STORES.tail(STORES.height - half), **given)
    (first + second).save(tmp_path / "ab")
    (second + first).save(tmp_path / "ba")
    for name in ("ab", "ba"):
        for _, value in json.loads((tmp_path / name).read_text())["body"]["moments"]:
            rows = value["by_cluster"]["values"]
            assert rows == sorted(rows)
    ab, ba = (incr.analyze(incr.load(tmp_path / name), control="c").rows for name in ("ab", "ba"))
    assert [(row.metric, row.arm) for row in ab] == [(row.metric, row.arm) for row in ba]
    assert [row.lift for row in ab] == pytest.approx([row.lift for row in ba], nan_ok=True)


def _cluster_values(body):
    """The values of the first set of cluster rows found in a saved body."""
    if isinstance(body, dict):
        if isinstance(body.get("by_cluster"), dict):
            return body["by_cluster"]["values"]
        for item in body.values():
            if (found := _cluster_values(item)) is not None:
                return found
    if isinstance(body, list):
        for item in body:
            if (found := _cluster_values(item)) is not None:
                return found
    return None


@pytest.mark.parametrize(
    "edit",
    [lambda row: row.__setitem__(1, None), lambda row: row.__setitem__(1, row[1] + 1.0)],
    ids=["null", "edited"],
)
def test_a_file_whose_cluster_rows_do_not_add_up_is_refused(tmp_path, edit):
    path = tmp_path / "summary.json"
    text = _saved_summary(STORES, path)
    edit(_cluster_values(text["body"])[0])
    path.write_text(json.dumps(text))
    with pytest.raises(incr.IncrementError):
        incr.load(path)


def test_a_file_from_before_clusters_kept_their_rows_is_refused_when_a_covariate_needs_them(
    tmp_path,
):
    path = tmp_path / "summary.json"
    _saved_summary(STORES, path)
    text = json.loads(
        path.read_text(),
        object_hook=lambda one: {name: of for name, of in one.items() if name != "by_cluster"},
    )
    path.write_text(json.dumps(text))
    with pytest.raises(incr.Unsupported):
        incr.analyze(incr.load(path), control="c")


def test_a_store_alone_in_a_direction_gives_no_error_and_no_warning():
    # The third store is the only one with a value in the second direction, so it fits alone.
    z = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    totals, weights = np.array([1.0, 5.0, 2.0]), np.array([1.0, 2.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = least_squares.in_totals(z, totals, weights, np.array([0.0, 1.0]))
    assert fit.alone and math.isnan(fit.df)
