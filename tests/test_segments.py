"""What a user notices of `by=`: which segments there are, whose units each holds, and the refusals."""

from dataclasses import replace
from datetime import date
from functools import cache

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from scipy import stats

import increment as incr
from increment.cells import Needs
from increment.reading import read
from increment.result import DEGREES

SIZES = {"eu": (60, 60, 60), "us": (90, 80, 50), "apac": (60, 49, 60)}  # units of a, b and c


def users(sizes=SIZES):
    """One row per user in mixed order; spend rises with arm b, most of all in the us."""
    draw = np.random.default_rng(3)
    cells = [
        (country, arm)
        for country, held in sizes.items()
        for arm, n in zip("abc", held, strict=True)
        for _ in range(n)
    ]
    country, arm = map(
        np.array, zip(*(cells[i] for i in draw.permutation(len(cells))), strict=True)
    )
    lift = 1 + 0.2 * (arm == "b") * (country == "us")
    return pl.DataFrame(
        {
            "user": range(len(cells)),
            "variant": arm,
            "country": country,
            "plan": draw.choice(["free", "pro"], len(cells)),
            "spend": draw.normal(20, 4, len(cells)) * lift,
            "orders": draw.poisson(3, len(cells)) + 1.0,
            "bought": draw.random(len(cells)) < 0.4 * lift,
        }
    )


USERS = users()
METRICS = [incr.mean("spend"), incr.ratio("spend", "orders"), incr.conversion("bought")]
SPEC = incr.Spec(arm="variant", control="a", metrics=METRICS)
ALONE = SPEC.replace(metrics=METRICS[:1], segment_correction="none")


def analyze(data=USERS, spec=SPEC, **given):
    return incr.analyze(data, spec, **({"by": "country"} | given))


@cache
def usual():
    return analyze()


def changed(where, **values):
    """The users with other values where a condition holds."""
    return USERS.with_columns(
        pl.when(where).then(pl.lit(value)).otherwise(name).alias(name)
        for name, value in values.items()
    )


# Which segments, and in which order


SEGMENTS = [
    ([10, 9, 2], ["2", "9", "10"]),
    ([10.0, 2.5, None], ["2.5", "10", "__null__"]),
    ([10.0, 2.5, float("nan")], ["2.5", "10", "__null__"]),
    ([True, False, None], ["__null__", "false", "true"]),
    (["b", "B", None], ["B", "__null__", "b"]),
    (["10", "9", "x"], ["9", "10", "x"]),
    ([date(2025, 2, 1), date(2025, 1, 9), None], ["2025-01-09", "2025-02-01", "__null__"]),
]


def test_a_segment_is_each_value_in_order_and_no_value_is_one_too(library):
    for values, segments in SEGMENTS:
        key = pl.Series("key", values * 8)
        table = pl.DataFrame({"key": key, "arm": (["a"] * 3 + ["b"] * 3) * 4, "y": range(24)})
        if key.dtype == pl.Date and not isinstance(library(table), pl.DataFrame | pa.Table):
            table = table.with_columns(key.cast(pl.String))  # pandas has times, no days
        given = {"arm": "arm", "control": "a", "metrics": [incr.mean("y")], "by": "key"}
        result = incr.analyze(library(table), **given)
        assert [row.segment for row in result.rows] == segments
        assert sum(row.n_control + row.n_treatment for row in result.rows) == 24
        assert result.row(segment=values[0]).segment == incr.design.label(values[0])


def test_a_category_without_units_is_no_segment():
    countries = pl.Enum(["eu", "us", "apac", "mars"])
    result = analyze(USERS.with_columns(pl.col("country").cast(countries)))
    assert result.rows == usual().rows
    assert {row.segment for row in result.rows} == {"apac", "eu", "us"}


# Whose units


def test_a_segments_row_is_the_comparison_of_its_own_units():
    result = analyze(segment_correction="none")
    keys = [(row.metric, row.segment, row.arm) for row in result.rows]
    assert keys == [
        (metric.name, segment, arm)
        for metric in METRICS
        for segment in ("apac", "eu", "us")
        for arm in "bc"
    ]
    for segment in SIZES:
        alone = incr.analyze(USERS.filter(country=segment), SPEC)
        for row in alone.rows:
            split = result.row(metric=row.metric, segment=segment, arm=row.arm)
            for name in ("lift", "lift_lower", "lift_upper", "diff", "p_value", "n_control"):
                assert getattr(split, name) == getattr(row, name)


def test_a_unit_that_reads_single_users_gets_the_segment_of_each():
    """In order of exposure, which is not the table's."""
    held = read(
        USERS.reverse(), SPEC.replace(by="country", exposed="user"), {"spend": Needs(values=True)}
    )
    assert held.units.segment.tolist() == USERS["country"].to_list()


def test_neither_the_order_of_rows_nor_a_far_offset_moves_a_difference():
    assert analyze(USERS.sample(fraction=1.0, shuffle=True, seed=1)).rows == usual().rows
    spend = pl.col("spend").round(3)
    near, far = (analyze(USERS.with_columns(spend + offset), ALONE).rows for offset in (0, 2**30))
    for row, moved in zip(near, far, strict=True):
        assert (moved.diff, moved.diff_upper) == pytest.approx((row.diff, row.diff_upper), rel=1e-6)


def test_a_summary_serves_every_split_it_was_asked_for_also_in_parts():
    spec = SPEC.replace(metrics=METRICS[:2])
    whole = incr.summarize(USERS, spec, by=["country", "plan"])
    parts = [
        incr.summarize(part, spec, by=["country", "plan"])
        for part in (USERS[:100], USERS.filter(country="us")[:0], USERS[100:])
    ]
    added = parts[0] + parts[1] + parts[2]
    for by in ("country", "plan", None):
        want = analyze(spec=spec, by=by).rows
        assert analyze(whole, spec, by=by).rows == want
        for row, same in zip(want, analyze(added, spec, by=by).rows, strict=True):
            assert (row.metric, row.segment, row.arm) == (same.metric, same.segment, same.arm)
            assert (row.effect, row.effect_upper, row.p_value) == pytest.approx(
                (same.effect, same.effect_upper, same.p_value), rel=1e-10
            )
    spec = spec.replace(by="plan")
    kept = incr.summarize(USERS, spec)
    assert incr.analyze(kept, spec).rows == incr.analyze(USERS, spec).rows


STORES = pl.concat([USERS] * 3).with_columns(
    user=pl.int_range(3 * len(USERS)),
    store=pl.concat_str(pl.lit("s"), pl.int_range(3 * len(USERS)) % 30, "variant"),
    took=(pl.int_range(3 * len(USERS)) % 10) < pl.when(variant="a").then(2).otherwise(7),
)
BY_STORE = {
    "assigned": incr.Randomized(cluster="store"),
    "encouraged": incr.Encouragement(uptake="took", exclusion="none", cluster="store"),
}


@pytest.mark.parametrize("design", BY_STORE.values(), ids=BY_STORE)
def test_whole_clusters_are_counted_within_each_segment(design):
    """Stores have users of every country; a country's rows are those of its own users."""
    metrics = METRICS[:2] if design is BY_STORE["assigned"] else METRICS[:1]
    spec = SPEC.replace(design=design, metrics=metrics, segment_correction="none")
    result = analyze(STORES, spec)
    for segment in SIZES:
        alone = incr.analyze(STORES.filter(country=segment), spec.replace(segment_correction=None))
        own = [row for row in result.rows if row.segment == segment]
        # A segment's row also holds the degrees of freedom that segments are compared with.
        shown = [{k: v for k, v in row.extra.items() if k not in DEGREES.values()} for row in own]
        assert [
            replace(row, segment=None, extra=extra) for row, extra in zip(own, shown, strict=True)
        ] == [replace(row, segment=None) for row in alone.rows]
    assert {row.clusters_control for row in result.rows} == {30}


def test_a_segment_of_one_cluster_says_why_and_few_are_noted_once():
    shops = {"variant": ["a", "a", "a", "b"] * 15, "store": range(60), "country": "eu"}
    lone = {"variant": ["a", "b", "b"], "store": [60, 61, 63], "country": "us"}
    some = {"variant": ["a", "b"] * 5, "store": range(70, 80), "country": "apac"}
    table = pl.concat([pl.DataFrame(one, strict=False) for one in (shops, lone, some)] * 9)
    spend = np.random.default_rng(6).lognormal(3.0, 1.5, len(table))  # no `skewed_segments`
    spec = ALONE.replace(design=BY_STORE["assigned"], segment_correction=None)
    result = analyze(table.with_columns(spend=spend), spec)
    found = {row.segment: (row.reason, row.extra.get("family_size")) for row in result.rows}
    assert found == {"apac": (None, 2), "eu": (None, 2), "us": ("too_few_units", None)}
    (note,) = result.notes
    assert (note.code, note.metric) == ("few_clusters", "spend")
    assert note.details == {"clusters": {"apac": {"b": [5, 5]}}}


# Selected together, and what is not there


def test_segments_of_all_metrics_are_selected_together_and_decide_nothing():
    result = analyze(spec=SPEC.replace(metrics=METRICS[:2]))
    known = sorted(row.p_value for row in result.rows)
    count = max(k for k in range(1, 13) if known[k - 1] <= 0.10 * k / 12)
    assert [row.selected for row in result.rows] == [
        row.p_value <= known[count - 1] for row in result.rows
    ]
    for row in result.rows:
        level = min(0.10 * count / 12, 0.05) if row.selected else 0.05
        assert row.confidence == pytest.approx(1 - level)
        assert (row.finding in ("higher", "lower")) == row.selected
    assert {row.selected for row in result.rows} == {True, False}
    assert result.decision.verdict == "not_evaluated"
    assert "incomplete_scope" in result.decision.reasons


def test_a_bonferroni_level_is_shared_by_the_segments_a_metric_can_be_tested_in():
    lone = users({"eu": (50, 50, 50), "us": (50, 1, 50), "apac": (50, 0, 50)})
    result = analyze(lone, segment_correction="bonferroni")
    confidence = {row.metric: row.confidence for row in result.rows if row.confidence}
    # A mean has 4 cells with two units or more in both arms; the exact test takes a lone one too.
    want = {"spend": 1 - 0.05 / 4, "spend/orders": 1 - 0.05 / 4, "bought": 1 - 0.05 / 5}
    assert confidence == pytest.approx(want)


def test_a_segment_without_an_estimate_says_why_and_the_others_stand():
    b = pl.col("variant") == "b"
    table = changed(b & (pl.col("country") == "eu"), spend=None)
    table = table.filter(~(b & (pl.col("country") == "apac")))
    table = table.filter(
        ~(b & (pl.col("country") == "us")) | (pl.col("user").rank().over(b, "country") == 1)
    )
    result = analyze(table, SPEC.replace(metrics=[incr.mean("spend", missing="skip")]))
    found = {row.segment: (row.finding, row.reason) for row in result.rows if row.arm == "b"}
    assert found == {
        "apac": ("unavailable", "no_units"),
        "eu": ("unavailable", "no_values"),
        "us": ("unavailable", "too_few_units"),
    }
    assert all(row.effect is not None for row in result.rows if row.arm == "c")
    sizes = {row.extra.get("family_size") for row in result.rows}
    assert sizes == {4, None}  # three of arm c, and the one whose units have no value


# Cautions


def noted(code, result):
    return [note for note in result.notes if note.code == code]


@pytest.mark.parametrize("sizes", [(49, 60, 60), (60, 49, 60)], ids=["control", "treatment"])
def test_segments_with_fewer_than_fifty_units_in_an_arm_are_noted(sizes):
    table = users({"eu": sizes, "us": (90, 80, 50)})
    (note,) = noted("small_segments", analyze(table, ALONE))
    assert note.metric == "spend"
    arms = {"b": [sizes[0], sizes[1]]} | ({"c": [49, 60]} if sizes[0] == 49 else {})
    assert note.details == {"units": {"eu": arms}}
    assert not analyze(table, ALONE, by=None).notes
    daily = table.with_columns(
        on=pl.lit(date(2025, 3, 1)), day=pl.lit([date(2025, 3, 1), date(2025, 3, 2)])
    ).explode("day")
    days = {"unit": "user", "date": "day", "exposed": "on", "trend": "daily"}
    watched = analyze(daily, ALONE.replace(segment_correction=None), **days)
    assert noted("small_days", watched) and not noted("small_segments", watched)


def test_a_column_whose_values_are_no_groups_is_noted():
    def told(by):
        return noted("many_segments", analyze(USERS.with_columns(country=by), ALONE))

    row = pl.col("user")
    (note,) = told(pl.when(row < 300).then(-1).otherwise(row))
    segments = len(USERS) - 300 + 1
    assert note.details == {"segments": segments, "with_numbers": 1} and segments > 100
    assert not told(row % 101) and not told(row % 3)


def test_a_note_does_not_list_very_many_segments():
    many = USERS.with_columns(country=pl.col("user") // 12)
    (note,) = noted("small_segments", analyze(many, ALONE))
    assert len(note.details["units"]) > 40 and len(note.message) < 100


CROWD = pl.concat([USERS] * 4).with_columns(user=pl.int_range(4 * len(USERS)))
IN_B = pl.col("variant") == "b"
FIFTH = pl.col("user") % 5 == 0
SPLITS = {  # the segment of each unit, and whether the arms' shares differ
    "bought because of the arm": (
        pl.when(IN_B).then(FIFTH | (pl.col("user") % 7 == 0)).otherwise(FIFTH),
        True,
    ),
    "beside segments too small to test": (
        pl.when(pl.col("user") < 9).then(pl.col("user")).otherwise(IN_B & FIFTH).cast(pl.Int64),
        True,
    ),
    "none of it from the arm": (FIFTH, False),
    "every segment too small": (pl.col("user") // 9, False),
    "one segment": (pl.lit("all"), False),
}


@pytest.mark.parametrize("split", SPLITS)
def test_a_segment_that_goes_with_the_arm_is_noted(split):
    """As it does when treatment moves units between segments."""
    segment, related = SPLITS[split]
    table = CROWD.with_columns(segment.alias("tier"))
    whole = analyze(table, ALONE, by="tier")
    halves = [incr.summarize(part, ALONE, by="tier") for part in (table[:900], table[900:])]
    for result in (whole, analyze(halves[0] + halves[1], ALONE, by="tier")):
        found = noted("segments_differ_by_arm", result)
        assert bool(found) == related
        for note in found:
            units = pl.DataFrame(list(note.details["units"].values()))
            assert units.sum().row(0, named=True) == whole.sample_ratio.counts
            large = units.filter(pl.sum_horizontal(pl.all()) > 99)  # the others add up to a few
            p = stats.chi2_contingency(large.to_numpy(), correction=False).pvalue
            assert note.metric is None and p < 0.001
            assert note.details["p_value"] == pytest.approx(p)


def test_missing_values_alone_do_not_make_segments_differ_by_arm():
    lost = pl.when(IN_B & FIFTH).then(None).otherwise("spend").alias("spend")
    kept = ALONE.replace(metrics=[incr.mean("spend", missing="skip")], by="tier")
    table = CROWD.with_columns(lost, tier=FIFTH)
    for data in (table, incr.summarize(table, kept)):
        assert not noted("segments_differ_by_arm", incr.analyze(data, kept))


def spread(control, treatment, values):
    """Three segments with these units per arm, and values drawn for them."""
    arm, draw = ["a"] * control + ["b"] * treatment, np.random.default_rng(2)
    return pl.DataFrame(
        {
            "variant": arm * 3,
            "country": np.repeat(["eu", "us", "apac"], len(arm)),
            "spend": values(draw, 3 * len(arm)) + 10.0 * (np.array(arm * 3) == "b"),
            "orders": draw.lognormal(0.0, 0.02, 3 * len(arm)),
        }
    )


def skewed(draw, n):
    return draw.lognormal(3.0, 1.5, n)


def even(draw, n):
    return draw.normal(20.0, 1.0, n)


def somewhat(draw, n):
    return draw.gamma(4.0, 5.0, n)  # skewness 1


@pytest.mark.parametrize(
    ("metric", "sizes", "values", "cautioned"),
    [
        (METRICS[1], (900, 100), skewed, True),
        (METRICS[0], (100, 900), skewed, True),
        (METRICS[0], (500, 500), skewed, False),
        (METRICS[0], (900, 60), somewhat, True),
        (METRICS[0], (900, 300), somewhat, False),
        (METRICS[0], (900, 100), even, False),  # the effect in one arm is no skewness
        (METRICS[0], (40, 6), even, False),  # nor is noise
    ],
)
def test_skewed_values_in_unequal_arms_are_noted_once(metric, sizes, values, cautioned):
    table = spread(*sizes, values)
    found = noted("skewed_segments", analyze(table, ALONE.replace(metrics=[metric])))
    assert [(note.metric, len(note.details["segments"])) for note in found] == (
        [(metric.name, 3)] if cautioned else []
    )
    assert not noted("skewed_segments", analyze(table, ALONE.replace(metrics=[metric]), by=None))


def test_a_ratio_is_not_skewed_by_what_its_denominator_explains():
    table = spread(900, 100, even)
    draw = np.random.default_rng(1)
    many = draw.gamma(1.5, 2.0, len(table))
    table = table.with_columns(spend=20.0 * many + even(draw, len(table)) - 20.0, orders=many)
    result = analyze(table, ALONE.replace(metrics=METRICS[:2]))
    assert [note.metric for note in noted("skewed_segments", result)] == ["spend"]


def test_a_summary_tells_of_a_skewed_denominator():
    table = spread(60, 60, skewed).with_columns(orders=pl.col("spend"))
    held = incr.summarize(table, ALONE.replace(metrics=METRICS[1:2]), by="country")
    for data in (table, held):
        (note,) = noted("skewed_segments", analyze(data, ALONE.replace(metrics=METRICS[1:2])))
        assert note.metric == "spend/orders"


# The result


def test_the_segment_is_a_key_of_the_frame_the_row_and_the_file(tmp_path):
    result = usual()
    assert result.to_frame().columns[:3] == ["metric", "segment", "arm"]
    assert len(result.to_frame().columns) == 12
    assert result.row(metric="spend", segment="us", arm="b") in result.rows
    result.save(tmp_path / "saved")
    assert incr.load(tmp_path / "saved") == result


# Refusals: the call, the code, the field and the call its route leads to


TIMES = pa.array(range(len(USERS)), type=pa.time32("s"))
STATS = pl.DataFrame(
    {"metric": ["y"] * 2, "arm": ["a", "b"], "n": [9, 9], "mean": [1, 2], "sd": [1, 1]}
)
FAULTS = {
    "no such column": (
        lambda: analyze(by="region"),
        *("unknown_column", "by"),
        usual,
    ),
    "a list in every row": (
        lambda: analyze(USERS.with_columns(tags=pl.concat_list("plan")), by="tags"),
        *("invalid_option", "by"),
        usual,
    ),
    "a list in every row of pandas": (
        lambda: analyze(USERS.to_pandas().assign(tags=[["x"]] * len(USERS)), by="tags"),
        *("invalid_option", "by"),
        usual,
    ),
    "times of day": (
        lambda: analyze(USERS.to_arrow().append_column("at", TIMES), by="at"),
        *("invalid_option", "by"),
        usual,
    ),
    "a split the summary lacks": (
        lambda: analyze(incr.summarize(USERS, SPEC, by="plan")),
        *("unsupported", "by"),
        lambda: analyze(incr.summarize(USERS, SPEC, by=["plan", "country"])),
    ),
    "statistics of your own": (
        lambda: incr.analyze(
            incr.Summary.from_stats(STATS, metrics=[incr.mean("y")]), control="a", by="country"
        ),
        *("unsupported", "by"),
        usual,
    ),
    "a column twice": (
        lambda: incr.summarize(USERS, SPEC, by=["plan", "plan"]),
        *("invalid_option", "by"),
        lambda: incr.summarize(USERS, SPEC, by=["plan"]),
    ),
    "a column that is an outcome": (
        lambda: incr.summarize(USERS, SPEC, by=["plan", "spend"]),
        *("conflicting_option", "by"),
        lambda: incr.summarize(USERS, SPEC, by=["plan"]),
    ),
    "a split the spec already sets": (
        lambda: incr.summarize(USERS, SPEC.replace(by="plan"), by=["country"]),
        *("conflicting_option", "by"),
        lambda: incr.summarize(USERS, SPEC.replace(by="plan")),
    ),
    "parts split by other columns": (
        lambda: incr.summarize(USERS, SPEC, by="plan") + incr.summarize(USERS, SPEC),
        *("conflicting_option", "summary"),
        lambda: incr.summarize(USERS, SPEC) + incr.summarize(USERS, SPEC),
    ),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_fault_is_refused_and_its_route_works(fault):
    call, code, field, route = FAULTS[fault]
    with pytest.raises(incr.IncrementError) as raised:
        call()
    assert (raised.value.code, raised.value.field) == (code, field) and raised.value.route
    assert route()


def test_a_pandas_column_of_mixed_values_is_read_by_label():
    table = USERS.to_pandas().assign(
        key=pd.Series([1, "1", 2.0, None] * 200, dtype=object)[: len(USERS)]
    )
    assert {row.segment for row in analyze(table, by="key").rows} == {"1", "2", "__null__"}
