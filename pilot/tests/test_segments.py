"""What a user notices of `by=`: which segments there are, whose units each holds, and the refusals."""

from datetime import date

import incr
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from incr.cells import Needs
from incr.reading import read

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
LIBRARIES = {
    "polars": pl.DataFrame,
    "pandas": pl.DataFrame.to_pandas,
    "pyarrow": pl.DataFrame.to_arrow,
}


def analyze(data=USERS, spec=SPEC, **given):
    return incr.analyze(data, spec, **({"by": "country"} | given))


def changed(where, **values):
    """The users with other values where a condition holds."""
    return USERS.with_columns(
        pl.when(where).then(pl.lit(value)).otherwise(name).alias(name)
        for name, value in values.items()
    )


# Which segments, and in which order


@pytest.mark.parametrize("library", LIBRARIES)
@pytest.mark.parametrize(
    ("values", "segments"),
    [
        ([10, 9, 2], ["2", "9", "10"]),
        ([10.0, 2.5, None], ["2.5", "10", "__null__"]),
        ([10.0, 2.5, float("nan")], ["2.5", "10", "__null__"]),
        ([True, False, True], ["false", "true"]),
        (["b", "B", None], ["B", "__null__", "b"]),
        (["10", "9", "x"], ["9", "10", "x"]),
        ([date(2025, 2, 1), date(2025, 1, 9), None], ["2025-01-09", "2025-02-01", "__null__"]),
    ],
)
def test_a_segment_is_each_value_in_order_and_no_value_is_one_too(library, values, segments):
    table = pl.DataFrame({"key": values * 8, "arm": (["a"] * 3 + ["b"] * 3) * 4, "y": range(24)})
    if isinstance(values[0], date) and library == "pandas":
        table = table.with_columns(pl.col("key").cast(pl.String))  # pandas has times, no days
    data = LIBRARIES[library](table)
    result = incr.analyze(data, arm="arm", control="a", metrics=[incr.mean("y")], by="key")
    assert [row.segment for row in result.rows] == segments
    assert sum(row.n_control + row.n_treatment for row in result.rows) == 24
    assert result.row(segment=values[0]).segment == incr.design.label(values[0])


def test_a_category_without_units_is_no_segment():
    countries = pl.Enum(["eu", "us", "apac", "mars"])
    result = analyze(USERS.with_columns(pl.col("country").cast(countries)))
    assert result.rows == analyze().rows
    assert {row.segment for row in result.rows} == {"apac", "eu", "us"}


# Whose units


@pytest.mark.parametrize("library", LIBRARIES)
def test_a_segments_row_is_the_comparison_of_its_own_units(library):
    result = analyze(LIBRARIES[library](USERS), segment_correction="none")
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
    assert analyze(USERS.sample(fraction=1.0, shuffle=True, seed=1)).rows == analyze().rows
    spend = pl.col("spend").round(3)
    near, far = (analyze(USERS.with_columns(spend + offset), ALONE).rows for offset in (0, 2**30))
    for row, moved in zip(near, far, strict=True):
        assert (moved.diff, moved.diff_upper) == pytest.approx((row.diff, row.diff_upper), rel=1e-6)


def test_a_summary_serves_every_split_it_was_asked_for_also_in_parts():
    whole = incr.summarize(USERS, SPEC, by=["country", "plan"])
    parts = [
        incr.summarize(part, SPEC, by=["country", "plan"])
        for part in (USERS[:100], USERS.filter(country="us")[:0], USERS[100:])
    ]
    added = parts[0] + parts[1] + parts[2]
    for by in ("country", "plan", None):
        want = analyze(by=by).rows
        assert analyze(whole, by=by).rows == want
        for row, same in zip(want, analyze(added, by=by).rows, strict=True):
            assert (row.metric, row.segment, row.arm) == (same.metric, same.segment, same.arm)
            assert (row.effect, row.effect_upper, row.p_value) == pytest.approx(
                (same.effect, same.effect_upper, same.p_value), rel=1e-10
            )
    kept = incr.summarize(USERS, SPEC.replace(by="plan"))
    assert incr.analyze(kept, SPEC.replace(by="plan")).rows == analyze(by="plan").rows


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


def test_segments_with_fewer_than_fifty_units_in_an_arm_are_noted():
    (note,) = analyze(spec=SPEC.replace(metrics=METRICS[:1])).notes
    assert (note.code, note.metric) == ("small_segments", "spend")
    assert note.details == {"units": {"apac": {"b": [60, 49]}}}
    assert analyze(by=None).notes == ()


# The result


def test_the_segment_is_a_key_of_the_frame_the_row_and_the_file(tmp_path):
    result = analyze()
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
STORES = incr.Randomized(cluster="plan")
FAULTS = {
    "no such column": (
        lambda: analyze(by="region"),
        *("unknown_column", "by"),
        analyze,
    ),
    "a list in every row": (
        lambda: analyze(USERS.with_columns(tags=pl.concat_list("plan")), by="tags"),
        *("invalid_option", "by"),
        analyze,
    ),
    "a list in every row of pandas": (
        lambda: analyze(USERS.to_pandas().assign(tags=[["x"]] * len(USERS)), by="tags"),
        *("invalid_option", "by"),
        analyze,
    ),
    "times of day": (
        lambda: analyze(USERS.to_arrow().append_column("at", TIMES), by="at"),
        *("invalid_option", "by"),
        analyze,
    ),
    "two columns in one analysis": (
        lambda: analyze(by=["country", "plan"]),
        *("invalid_option", "by"),
        analyze,
    ),
    "whole clusters": (
        lambda: analyze(design=STORES),
        *("unsupported", "by"),
        lambda: analyze(by=None),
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
        analyze,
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
    with pytest.raises(incr.IncrError) as raised:
        call()
    assert (raised.value.code, raised.value.field) == (code, field) and raised.value.route
    assert route()


def test_a_pandas_column_of_mixed_values_is_read_by_label():
    table = USERS.to_pandas().assign(
        key=pd.Series([1, "1", 2.0, None] * 200, dtype=object)[: len(USERS)]
    )
    assert {row.segment for row in analyze(table, by="key").rows} == {"1", "2", "__null__"}
