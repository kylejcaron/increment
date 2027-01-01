"""What a user notices of reading a table: the sums each option gives, the counts and the refusals."""

import copy
import json
import sys
from dataclasses import replace
from datetime import date
from decimal import Decimal
from functools import reduce
from itertools import zip_longest
from operator import add

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment import Observational, Randomized, Sequential, Spec, conversion, mean, quantile, ratio
from increment.cells import SIZE, Needs, Slice
from increment.columns import missing, open_table
from increment.errors import IncrementError
from increment.moments import covariance
from increment.moments import mean as centre
from increment.reading import read, schema, summary_of, unit_table
from increment.summary import Summary

from .warehouse_support import connect

NAN = float("nan")
USERS = pl.DataFrame(
    {
        "user": ["u6", "u2", "u3", "u4", "u5", "u1"],
        "arm": ["t", "c", "t", "c", "t", "c"],
        "store": [1, 2, 1, 2, 3, 4],
        "day": [date(2025, 1, d) for d in (2, 1, 1, 3, 1, 2)],
        "spend": [6.0, None, 3.0, 4.0, 9.0, 2.0],
        "visits": [2, 1, 1, None, 4, 2],
        "bought": [True, None, False, True, True, False],
        "past": [1.0, 5.0, None, 3.0, 3.0, 4.0],
        "plan": ["pro", None, "free", "pro", "free", "pro"],
    }
)


STORES = Randomized(cluster="store")


def spec(*metrics, **given):
    return Spec(**{"metrics": metrics, "arm": "arm", "control": "c", **given})


def sums(metric, data=USERS, **given):
    """By arm: how many, each column's mean and variance, and the counts beside them."""
    found = read(data, spec(metric, **given)).moments
    shown = {}
    for arm in "ct":
        m = found[Slice(metric.name, arm)]
        columns = range(len(m.names) if m.n else 0)
        centres = [centre(m, j) for j in columns]
        spread = [covariance(m, j, j) if m.n > 1 else None for j in columns]
        shown[arm] = (m.n, centres, spread, m.successes or m.units or m.clipped)
    return shown


def close(shown):
    n, centres, spread, counts = shown
    spread = spread if None in spread else pytest.approx(spread, rel=1e-12)
    return n, pytest.approx(centres, rel=1e-12), spread, counts


@pytest.mark.parametrize(
    ("metric", "given", "control", "treatment"),
    [
        (mean("spend", missing="skip"), {}, (2, [3], [2], None), (3, [6], [9], None)),
        (mean("spend", missing="zero"), {}, (3, [2], [4], None), (3, [6], [9], None)),
        (
            ratio("spend", "visits", missing="skip"),  # out when either column is missing
            {},
            (1, [2, 2], [None, None], None),
            (3, [6, 7 / 3], [9, 7 / 3], None),
        ),
        (
            ratio("spend", "visits", missing="zero"),
            {},
            (3, [2, 1], [4, 1], None),
            (3, [6, 7 / 3], [9, 7 / 3], None),
        ),
        (conversion("bought", missing="skip"), {}, (2, [0.5], [0.5], 1), (3, [2 / 3], [1 / 3], 2)),
        (  # the zero that stands for a missing value is raised too
            mean("spend", missing="zero", floor=3.0, cap=6.0),
            {},
            (3, [10 / 3], [1 / 3], (2, 0)),
            (3, [5], [3], (0, 1)),
        ),
        (  # filled from both arms: the mean of 1, 5, 3, 3, 4
            mean("spend", missing="zero", covariate="past", covariate_missing="mean"),
            {},
            (3, [2, 4], [4, 1], None),
            (3, [6, 2.4], [9, 1.48], None),
        ),
        (  # over the totals of each store, beside its size
            mean("spend", missing="zero"),
            {"design": STORES},
            (2, [3, 1.5], [2, 0.5], 3),
            (2, [9, 1.5], [0, 0.5], 3),
        ),
        (
            ratio("spend", "visits", missing="skip"),
            {"design": STORES},
            (1, [2, 2], [None, None], 1),
            (2, [9, 3.5], [0, 0.5], 3),
        ),
    ],
)
def test_each_option_gives_the_sums_worked_out_by_hand(metric, given, control, treatment):
    assert sums(metric, **given) == {"c": close(control), "t": close(treatment)}


def test_an_arm_with_units_and_no_value_is_there_with_none():
    empty = USERS.with_columns(spend=pl.when(arm="t").then("spend"))
    assert sums(mean("spend", missing="skip"), empty)["c"] == (0, [], [], None)


def test_a_column_is_read_the_same_from_every_library_and_type(library):
    texts = USERS.with_columns(spend=pl.Series([" 6", None, "3.0", "4", "9e0", "2"]))
    small = USERS.with_columns(pl.col("spend").cast(pl.Float32))
    decimal = USERS.with_columns(pl.col("spend").cast(pl.Decimal(6, 2)))
    unknown = USERS.with_columns(pl.col("spend").fill_null(NAN))
    metric = mean("spend", missing="skip")
    for table in (texts, small, decimal, unknown):
        assert sums(metric, library(table)) == sums(metric)
    for metric in (ratio("spend", "visits", missing="skip"), conversion("bought", missing="skip")):
        assert sums(metric, library(USERS)) == sums(metric)


def big(n=3000):
    rng = np.random.default_rng(5)
    return pl.DataFrame(
        {
            "user": np.arange(n),
            "arm": rng.choice(["c", "t"], n),
            "y": 1e9 + rng.gamma(2.0, 3.0, n),
            "w": rng.integers(1, 5, n),
            "k": rng.random(n) < 0.3,
        }
    )


def measured(origin=1e9):
    return mean("y"), mean("y", name="limited", cap=origin + 8), ratio("y", "w"), conversion("k")


def test_neither_order_nor_a_far_origin_shows():
    table, wanted = big(), spec(*measured())
    held = read(table, wanted).moments
    assert read(table.sample(fraction=1.0, shuffle=True, seed=1), wanted).moments == held
    near = read(table.with_columns(pl.col("y") - 1e9), spec(*measured(0.0))).moments
    for key, m in held.items():
        assert covariance(m) == pytest.approx(covariance(near[key]), rel=1e-9)


def test_summaries_of_parts_add_up_to_the_rows():
    table, wanted = big(), spec(*measured(), unit="user")
    whole = read(table, wanted)
    one = table.filter(arm="c"), table.filter(arm="t").head(500), table.filter(arm="t").tail(-500)
    for parts in (table.iter_slices(700), one, [table, table.clear()]):
        added = read(reduce(add, [summary_of(part, wanted) for part in parts]), wanted)
        assert added.arms.units == whole.arms.units
        assert added.moments.keys() == whole.moments.keys()
        for key, m in added.moments.items():
            held = whole.moments[key]
            assert (m.n, m.successes, m.clipped) == (held.n, held.successes, held.clipped)
            for j in range(len(m.names)):
                assert centre(m, j) == pytest.approx(centre(held, j), rel=1e-12)
                assert covariance(m, 0, j) == pytest.approx(covariance(held, 0, j), rel=1e-9)
            assert m.c3 == (held.c3 and pytest.approx(held.c3, rel=1e-9))


def test_unit_table_counts_the_units_summary_of_counts_and_gives_the_asked_column():
    needs = {Y.name: Needs(columns=("plan",), values=True)}
    table = unit_table(USERS, spec(Y), needs)

    assert table.count() == summary_of(USERS, spec(Y)).arms.units
    assert list(table.values(None, Y, needs=needs)["plan"]) == USERS["plan"].to_list()


def test_unit_table_gives_an_asked_decimal_column_as_the_nearest_floats(library):
    written = ["0.57", "3.78", None, "0.29", "1.13", "2.01"]
    prices = [None if one is None else Decimal(one) for one in written]
    users = USERS.with_columns(
        price=pl.Series(prices, dtype=pl.Decimal(38, 18)),
        spend=pl.Series(prices, dtype=pl.Decimal(10, 2)),
    )
    spend = mean("spend", missing="skip")
    needs = {spend.name: Needs(columns=("price",), values=True)}
    nearest = [np.nan if one is None else float(one) for one in written]
    arrow_backed = users.to_arrow().to_pandas(types_mapper=pd.ArrowDtype)

    for data in (library(users), arrow_backed):
        values = unit_table(data, spec(spend), needs).values(None, spend, needs=needs)
        np.testing.assert_array_equal(values["price"], nearest)
        assert values["spend"] == pytest.approx(nearest, rel=1e-12, nan_ok=True)


def test_unit_table_refuses_a_fault_as_summary_of_does():
    (data, wanted), code, field, _ = FAULTS["no column"]
    with pytest.raises(IncrementError) as caught:
        unit_table(data, wanted, {})
    assert (caught.value.code, caught.value.field) == (code, field)


def test_a_summary_answers_for_the_metrics_it_holds():
    held = summary_of(USERS, spec(mean("spend", missing="zero"), design=STORES))
    judged = mean("spend", missing="zero", role="primary")
    found = read(held, Spec(control="c", metrics=[judged]))
    assert found.metrics == (judged,)
    assert found.arms.clusters == {"c": 2, "t": 2}
    assert found.moments[Slice("spend", "t")].names == ("spend", SIZE)
    halves = [USERS.filter(pl.col("store") > 2), USERS.filter(pl.col("store") <= 2)]
    added = reduce(add, [summary_of(half, spec(judged, design=STORES)) for half in halves])
    assert read(added, Spec(control="c")).arms.clusters == {"c": 2, "t": 2}


def test_your_own_statistics_read_as_the_rows_do(library):
    rows = big().with_columns(pl.col("y") - 1e9)
    by_arm = rows.group_by("arm")
    table = pl.concat(
        [
            by_arm.agg(n=pl.len(), mean=pl.mean("y"), sd=pl.std("y"), metric=pl.lit("y")),
            by_arm.agg(n=pl.len(), successes=pl.sum("k"), metric=pl.lit("k")),
        ],
        how="diagonal_relaxed",
    )
    metrics = [mean("y"), conversion("k")]
    held = read(Summary.from_stats(library(table), metrics=metrics), Spec(control="c"))
    whole = read(rows, spec(*metrics))
    assert held.arms.units == whole.arms.units
    assert held.arms.unchecked == "not_counted"
    for key, m in held.moments.items():
        assert centre(m) == pytest.approx(centre(whole.moments[key]), rel=1e-12)
        assert covariance(m) == pytest.approx(covariance(whole.moments[key]), rel=1e-12)
        assert m.successes == whole.moments[key].successes


def test_arms_are_labelled_as_text_and_the_control_is_found(library):
    for labels in ((False, True), (0, 1), ("2", "10")):
        table = USERS.with_columns(arm=pl.Series([labels[arm == "t"] for arm in USERS["arm"]]))
        for control in (labels[0], str(labels[0])):
            design = Randomized(allocation=dict.fromkeys([control, *labels[1:]], 0.5))
            design = Randomized() if control == "False" else design
            wanted = spec(mean("past", missing="zero"), control=control, design=design)
            found = read(library(table), wanted)
            assert list(found.arms.units) == [str(label).lower() for label in labels]
            assert found.control == str(labels[0]).lower()


def test_the_arm_counts_are_of_every_unit_and_every_declared_arm():
    design = Randomized(allocation={"c": 1, "t": 1, "x": 2}, scheme="independent", cluster="store")
    arms = read(USERS, spec(mean("spend", missing="skip"), unit="user", design=design)).arms
    assert (arms.units, arms.clusters) == ({"c": 3, "t": 3, "x": 0}, {"c": 2, "t": 2, "x": 0})
    assert (arms.shares, arms.scheme) == ({"c": 1, "t": 1, "x": 2}, "independent")
    assert (arms.unassigned, arms.mixed, arms.unchecked) == (0, 0, None)
    chosen = spec(mean("spend", missing="skip"), design=Observational(adjust=["past"]))
    assert read(USERS, chosen).arms.unchecked == "observational"


@pytest.mark.parametrize(("control", "arm"), ["ct", "tc"])
def test_a_row_names_the_arm_it_is_compared_with(control, arm):
    (row,) = incr.analyze(USERS, spec(Y, control=control)).rows
    assert (row.arm, row.control_arm, row.n_control, row.n_treatment) == (arm, control, 3, 3)


def test_values_per_unit_come_in_order_of_arrival(library):
    metric = mean("spend", missing="skip", cap=5, covariate="plan", covariate_missing="zero")
    wanted = spec(metric, unit="user", exposed="day")
    needs = {"spend": Needs(moments=False, values=True)}
    found = read(library(USERS), wanted, needs)
    assert list(found.units.id) == ["u2", "u3", "u5", "u1", "u6", "u4"]
    assert list(found.units.arm) == ["c", "t", "t", "c", "t", "c"]
    values = found.values(metric, None)
    np.testing.assert_array_equal(values["spend"], [NAN, 3, 5, 2, 5, 4])
    assert list(values["plan"]) == [None, "free", "free", "pro", "pro", "pro"]


def test_values_missing_more_in_one_arm_are_noted():
    table = big().with_columns(pl.col("w").cast(float))
    lost = {"arm": pl.col("arm") == "t", "both": pl.lit(value=True)}
    tenth = pl.col("user") % 10 == 0
    for where, code in (("arm", "missing_differs_by_arm"), ("both", "values_skipped")):
        gap = table.with_columns(y=pl.when(~(tenth & lost[where])).then("y"))
        for data in (gap, summary_of(gap, spec(mean("y", missing="skip")))):
            found = read(data, spec(mean("y", missing="skip")))
            (note,) = found.notes
            assert note.code == code
            gone, units = note.details["missing"], note.details["units"]
            assert all(
                f"{gone[arm]:,} of {units[arm]:,} in {arm!r}" in note.message for arm in units
            )
            split = [[gone[arm], units[arm] - gone[arm]] for arm in units]
            chance = stats.chi2_contingency(split, correction=False).pvalue
            assert note.details["p_value"] == pytest.approx(chance, rel=1e-9, abs=0.0)
    few = table.with_columns(y=pl.when(arm="c").then("y"))
    (note,) = read(few.head(12), spec(mean("y", missing="skip"))).notes
    assert note.code == "values_skipped"  # too few to tell whether the arms differ
    assert not read(table, spec(mean("y", missing="skip"))).notes  # nobody is left out
    zero = spec(mean("y", missing="zero"))
    assert not read(few, zero).notes and not read(summary_of(few, zero), zero).notes
    # In clusters the units are counted, and not the clusters.
    store = pl.format("{}{}", "arm", pl.col("user") // 5)
    stores = table.with_columns(user=store, y=pl.when(pl.col("user") % 7 != 0).then("y"))
    chosen = spec(mean("y", missing="skip"), design=Randomized(cluster="user"))
    lone = stores.filter(pl.col("y").is_null()).group_by("arm").len().rows()
    for data in (stores, summary_of(stores, chosen)):
        (note,) = read(data, chosen).notes
        assert (note.code, note.details["missing"]) == ("values_skipped", dict(lone))
        assert note.details["p_value"] is None  # units of a cluster go missing together
        assert note.details["units"] == dict(stores.group_by("arm").len().rows())
    filled = mean("spend", missing="zero", covariate="past", covariate_missing="zero")
    (note,) = read(USERS, spec(filled)).notes
    assert (note.code, note.details["filled"]) == ("covariate_filled", {"c": 0, "t": 1})


def test_what_a_column_holds_is_told_in_the_words_of_the_schema(library):
    table = USERS.with_columns(lists=pl.Series([[1]] * 6), never=pl.Series([None] * 6))
    table = library(table.with_columns(spend=pl.col("spend").fill_null(NAN)))
    words = {"spend": "number", "bought": "boolean", "plan": "category", "day": "time"}
    found = schema(table)
    assert {name: found.get(name) for name in words} == words
    assert found["never"] == "number"  # nothing in it says otherwise
    frame = open_table(table)
    for name in ("spend", "bought", "plan"):
        np.testing.assert_array_equal(missing(frame[name]), USERS[name].is_null())


Y = mean("past", missing="zero")


def changed(**columns):
    return USERS.with_columns(**{name: pl.Series(cells) for name, cells in columns.items()})


SCHEDULED = Randomized(allocation={"c": 1, "t": 1}, scheme="independent")
LOOK = spec(
    Y,
    unit="user",
    exposed="day",
    design=SCHEDULED,
    sequential=Sequential(method="asymptotic", expected_units=600),
)
MANY = pl.concat([USERS.with_columns(user=pl.col("user") + f"@{n}") for n in range(4)])
# Each fault: the data and the spec, the code and field of its refusal, and the route followed.
FAULTS = {
    "lazy": ((USERS.lazy(), spec(Y)), "invalid_option", "data", (USERS, spec(Y))),
    "no column": ((USERS, spec(mean("z"))), "unknown_column", "metrics", (USERS, spec(Y))),
    "lists": (
        (changed(arm=[["c"]] * 6), spec(Y)),
        "invalid_option",
        "arm",
        (USERS, spec(Y)),
    ),
    "a ratio to itself": (
        (USERS, spec(ratio("spend", "spend", missing="zero"))),
        "conflicting_option",
        "metrics",
        (USERS, spec(ratio("spend", "visits", missing="zero"))),
    ),
    "reserved label": (
        (changed(arm=["c", "(unassigned)"] * 3), spec(Y)),
        "ambiguous_labels",
        "arm",
        (USERS, spec(Y)),
    ),
    "labels alike": (
        (USERS.to_pandas().assign(arm=["c", 1, "1"] * 2), spec(Y)),
        "ambiguous_labels",
        "arm",
        (USERS, spec(Y)),
    ),
    "text": ((USERS, spec(mean("plan"))), "not_numeric", "metrics", (USERS, spec(Y))),
    "no id": (
        (changed(user=["a", None, "b", "d", "e", "f"]), spec(Y, unit="user")),
        "missing_values",
        "unit",
        (USERS, spec(Y, unit="user")),
    ),
    "infinite": (
        (changed(past=[float("inf")] * 6), spec(Y)),
        "missing_values",
        "metrics",
        (changed(past=[None] * 6), spec(Y)),
    ),
    "no arm": (
        (changed(arm=["c", "t", None] * 2), spec(Y)),
        "missing_values",
        "arm",
        (changed(arm=["c", "t", None] * 2).drop_nulls("arm"), spec(Y)),
    ),
    "never exposed": (
        (changed(day=[None, 1, 2, 3, 4, 5]), LOOK),
        "missing_values",
        "exposed",
        (changed(day=[None, 1, 2, 3, 4, 5]).drop_nulls("day"), LOOK),
    ),
    "twice": (
        (pl.concat([USERS, USERS]), spec(Y, unit="user")),
        "duplicate_units",
        "unit",
        (pl.concat([USERS, USERS]).unique("user"), spec(Y, unit="user")),
    ),
    "no such control": (
        (USERS, spec(Y, control="b")),
        "unknown_control",
        "control",
        (USERS, spec(Y, control="t")),
    ),
    "no control among many labels": (
        (MANY, spec(Y, arm="user")),
        "unknown_control",
        "arm",
        (MANY, spec(Y)),
    ),
    "no control": ((USERS, spec(Y, control=None)), "missing_option", "control", (USERS, spec(Y))),
    "no rows": ((USERS[:0], spec(Y)), "too_few_arms", "data", (USERS, spec(Y))),
    "missing outcome": (
        (USERS, spec(mean("spend"))),
        "missing_values",
        "metrics",
        (USERS, spec(mean("spend", missing="skip"))),
    ),
    "a gap in a covariate": (
        (USERS, spec(mean("store", covariate="past"))),
        "missing_values",
        "covariate",
        (USERS, spec(mean("store", covariate="past", covariate_missing="mean"))),
    ),
    "a date for a covariate": (
        (USERS, spec(mean("store", covariate="day"))),
        "not_numeric",
        "metrics",
        (USERS, spec(mean("store", covariate="past", covariate_missing="mean"))),
    ),
    "a category without its units": (
        (USERS, spec(mean("store", covariate="plan"))),
        "unsupported",
        "metrics",
        (USERS, spec(mean("store", covariate="past", covariate_missing="mean"))),
    ),
    "not binary": (
        (USERS, spec(conversion("store"))),
        "not_binary",
        "metrics",
        (USERS, spec(mean("store"))),
    ),
    "no cluster": (
        (changed(store=[1, 2, 1, 2, None, 4]), spec(Y, design=STORES)),
        "missing_values",
        "cluster",
        (USERS, spec(Y, design=STORES)),
    ),
    "a cluster in two arms": (
        (changed(store=[1, 1, 2, 2, 3, 3]), spec(Y, design=STORES)),
        "split_cluster",
        "cluster",
        (USERS, spec(Y, design=STORES)),
    ),
    "only control": ((changed(arm=["c"] * 6), spec(Y)), "too_few_arms", "arm", (USERS, spec(Y))),
    "undeclared arm": (
        (USERS, spec(Y, design=Randomized(allocation={"c": 1, "x": 1}))),
        "undeclared_arm",
        "allocation",
        (USERS, spec(Y, design=Randomized(allocation={"c": 1, "x": 1, "t": 1}))),
    ),
    "past the floats": (
        (changed(past=[1e200, 2e200, 1e200, 0.0, 0.0, 1.0]), spec(Y)),
        "not_representable",
        "metrics",
        (changed(past=[1.0, 2.0, 1.0, 0.0, 0.0, 1e-200]), spec(Y)),
    ),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_fault_is_refused_and_its_route_works(fault):
    refused, code, field, followed = FAULTS[fault]
    with pytest.raises(IncrementError) as caught:
        read(*refused)
    error = caught.value
    assert (error.code, error.field) == (code, field)
    assert error.route
    assert read(*followed).moments


def test_split_clusters_are_counted_and_their_rows_found(library):
    shops = [f"shop {n}" for n in range(6)]
    rows = [(shop, "ct"[at % 2]) for at, shop in enumerate(shops) for _ in range(9)]
    rows += [(shops[at], "tc"[at % 2]) for at in (4, 1, 2, 0)]
    table = pl.DataFrame(rows, schema=["shop", "arm"], orient="row").with_row_index("user")
    data = library(table.with_columns(y=1.0))
    with pytest.raises(IncrementError) as caught:
        read(data, spec(mean("y"), unit="user", design=Randomized(cluster="shop")))
    error = caught.value
    assert error.details["clusters"] == 4
    assert "shop 1" not in str(error)  # a cluster may be a person
    assert "cluster=" not in error.route  # without it the units would count as independent
    imported, find = error.details["find"].split("; ")
    exec(imported, names := {"data": data})
    assert len(eval(find, names)) == 40


@pytest.mark.parametrize(
    ("cells", "numbers"),
    [
        (["$12.00", "-$1,200.50", None, "3", "$0.00", "£ 7"], [12.0, -1200.5, None, 3.0, 0.0, 7.0]),
        (["yes", "no", None, "Yes", "no", "yes "], [1.0, 0.0, None, 1.0, 0.0, 1.0]),
    ],
)
def test_text_that_is_no_number_is_quoted_with_the_line_that_mends_it(library, cells, numbers):
    data = library(USERS.with_columns(paid=pl.Series(cells)))
    given = spec(mean("paid", missing="skip"))
    with pytest.raises(IncrementError) as caught:
        read(data, given)
    error = caught.value
    assert (error.code, error.details["value"]) == ("not_numeric", cells[0])
    exec(error.details["mend"], names := {"data": data})
    wanted = read(USERS.with_columns(paid=pl.Series(numbers)), given)
    found = read(names["data"], given)
    assert (found.moments, found.arms) == (wanted.moments, wanted.arms)


# A unit; commas for a decimal point; a point between thousands.
@pytest.mark.parametrize("first", ["1 kg", "12,50", "€1.234"])
def test_text_that_could_be_two_numbers_is_quoted_and_not_mended(first):
    data = USERS.with_columns(paid=pl.Series([first, "2", None, "3", "4", "5"]))
    with pytest.raises(IncrementError) as caught:
        read(data, spec(mean("paid", missing="skip")))
    assert (caught.value.code, caught.value.details["value"]) == ("not_numeric", first)
    assert "mend" not in caught.value.details


@pytest.mark.parametrize(
    "cells",
    [[[1, 2]] * 6, [{"a": 1}] * 6, [{1}] * 6, ["1", [2]] * 3],
    ids=["list", "dict", "set", "mixed"],
)
def test_cells_that_hold_several_values_are_no_numbers(cells):
    """As read wrongly from JSON; pandas keeps them as objects."""
    frame = pd.DataFrame({"arm": ["a", "b"] * 3, "y": cells, "w": [1.0, 2.0, 3.0, 4.0, 5.0, 7.0]})
    for metric in (mean("y"), mean("w", covariate="y")):
        with pytest.raises(IncrementError) as caught:
            incr.analyze(frame, arm="arm", control="a", metrics=[metric])
        assert caught.value.code == "not_numeric" and "'y'" in str(caught.value)
        assert "mend" not in caught.value.details


def test_the_rows_of_a_unit_that_recurs_are_found(library):
    twice = pl.concat([USERS, USERS.head(2)])
    for table, more in ((twice, {}), (twice.with_columns(day=1), {"date": "day"})):
        data = library(table)
        with pytest.raises(IncrementError) as caught:
            read(data, spec(Y, unit="user", **more))
        imported, find = caught.value.details["find"].split("; ")
        exec(imported, names := {"data": data})
        assert (caught.value.code, len(eval(find, names))) == ("duplicate_units", 4)


def test_an_arm_close_to_a_planned_one_may_be_misspelled():
    for label, hinted in (("T ", True), ("holdout", False)):
        table = USERS.with_columns(arm=pl.col("arm").replace("t", label))
        with pytest.raises(IncrementError) as caught:
            read(table, spec(Y, design=Randomized(allocation={"c": 1, "t": 1})))
        assert ("fix the spelling, if it is 't'" in caught.value.route) == hinted


def test_the_segment_without_a_value_is_explained():
    given = spec(Y, by="plan")
    for data in (USERS, summary_of(USERS, spec(Y), "plan")):
        codes = {note.code: note.message for note in read(data, given).notes}
        assert "'__null__'" in codes["segment_without_value"]
    codes = {note.code for note in read(USERS.fill_null("pro"), given).notes}
    assert "segment_without_value" not in codes


def test_an_arm_with_a_space_at_its_end_or_without_a_name_is_named_in_a_note():
    """As a CSV written by hand holds them: each stays an arm of its own."""
    table = changed(arm=["t", "c", " t", "c", "", "c"])
    for data in (table, summary_of(table, spec(Y))):
        found = read(data, spec(Y))
        assert found.arms.units == {"": 1, " t": 1, "c": 3, "t": 1}
        (note,) = (note for note in found.notes if note.code == "untidy_arms")
        assert note.details == {"arms": ("", " t")} and "' t'" in note.message
    assert "untidy_arms" not in {note.code for note in read(USERS, spec(Y)).notes}


def test_a_covariate_without_a_value_costs_the_sums_of_its_metric_alone():
    empty = mean("store", covariate="past", covariate_missing="mean", name="empty")
    found = read(changed(past=[None] * 6), spec(empty, mean("store")))
    held = found.moments
    assert np.isnan(held[Slice("empty", "t")].ref[1]) and not found.notes
    assert held[Slice("store", "t")].ref == held[Slice("empty", "t")].ref[:1]


@pytest.mark.parametrize("control", ["c", 73])
def test_a_wrong_column_of_arms_shows_none_of_what_it_holds(control):
    with pytest.raises(IncrementError) as caught:
        read(MANY, spec(Y, arm="user", control=control))
    error = caught.value
    assert (error.value, error.allowed, error.details) == ("user", None, {"labels": 24})
    assert "@" not in str(error)
    ids = MANY.to_pandas().assign(user=[*range(23), "7"])
    with pytest.raises(IncrementError) as caught:  # two of many labels read the same
        read(ids, spec(Y, arm="user"))
    assert (caught.value.code, caught.value.value) == ("ambiguous_labels", "<str>")


def test_a_first_exposure_is_not_asked_for_where_nothing_uses_it():
    never = changed(day=[None, 1, 2, 3, 4, 5])
    assert read(never, spec(Y, exposed="day")).moments == read(USERS, spec(Y)).moments


def test_whole_numbers_past_the_floats_are_rounded_in_every_library(library):
    for gap in (None, 1):
        table = changed(past=[2**53 + 1, 2**60 + 1, gap, 5, 6, 7])
        floats = [float(2**53 + 1), float(2**60 + 1), float(gap or 0), 5.0, 6.0, 7.0]
        found = sums(mean("past", missing="zero"), library(table))
        assert found == sums(mean("past"), changed(past=floats))


def test_the_first_fault_in_the_order_of_the_table_is_told():
    table = pl.concat([changed(user=["a"] * 6, arm=["c", None] * 3), USERS])
    order = [("arm", spec(mean("spend"), unit="user", control="x"))]
    order += [("unit", order[0][1]), ("control", order[0][1]), ("metrics", spec(mean("spend")))]
    tables = [table, table.drop_nulls("arm"), USERS, USERS]
    for (field, wanted), data in zip(order, tables, strict=True):
        with pytest.raises(IncrementError) as caught:
            read(data, wanted)
        assert caught.value.field == field


STATS = {"metric": ["y", "y"], "arm": ["c", "t"], "n": [5, 5], "mean": [1.0, 2.0], "sd": [1.0, 1.0]}
COUNTS = {"metric": ["y", "y"], "arm": ["c", "t"], "n": [5, 5], "successes": [1, 2]}


@pytest.mark.parametrize(
    ("change", "metric", "code", "field"),
    [
        ({"std": [1, 1]}, mean("y"), "invalid_option", "stats"),
        ({"successes": [1, 1]}, mean("y"), "invalid_option", "successes"),
        ({"metric": ["y", "z"]}, mean("y"), "unknown_metric", "metric"),
        ({"arm": ["c", "c"]}, mean("y"), "duplicate_units", "arm"),
        ({"arm": ["c", ""]}, mean("y"), "missing_values", "arm"),
        ({"n": [5, -1]}, mean("y"), "impossible_moments", "n"),
        ({"n": [5, None]}, mean("y"), "missing_values", "n"),
        ({"n": [5, 0]}, mean("y"), "impossible_moments", "mean"),
        ({"n": [5, 1]}, mean("y"), "impossible_moments", "sd"),
        ({"sd": [None, None]}, mean("y"), "missing_values", "sd"),
        ({"n": [5, 4.5]}, mean("y"), "impossible_moments", "n"),
        ({"mean": [1.0, NAN]}, mean("y"), "missing_values", "mean"),
        ({"mean": ["1", "2"]}, mean("y"), "not_numeric", "mean"),
        ({"sd": [1.0, -1.0]}, mean("y"), "impossible_moments", "sd"),
        ({"sd": [1.0, 1e200]}, mean("y"), "not_representable", "sd"),
        ({}, mean("y", cap=3.0), "unsupported", "cap"),
        ({}, ratio("y", "w", name="y"), "unsupported", "metrics"),
        ({}, mean("z"), "unknown_metric", "metric"),
        ({"successes": [1, 6]}, conversion("y"), "impossible_moments", "successes"),
        ({"successes": [1, None]}, conversion("y"), "missing_values", "successes"),
        ({"n": [5, 0]}, conversion("y"), "impossible_moments", "successes"),
    ],
)
def test_statistics_that_cannot_be_are_refused(change, metric, code, field):
    held = COUNTS if metric.kind == "conversion" else STATS
    with pytest.raises(IncrementError) as caught:
        Summary.from_stats(pl.DataFrame(held | change, strict=False), metrics=[metric])
    assert (caught.value.code, caught.value.field) == (code, field)
    good = (conversion if metric.kind == "conversion" else mean)("y")
    assert Summary.from_stats(pl.DataFrame(held), metrics=[good]).moments


@pytest.mark.parametrize("arm", ["c", "t"])
@pytest.mark.parametrize("values", [[], [4.0]], ids=["nobody", "one unit"])
@pytest.mark.parametrize("empty", [None, NAN, 0.0])
def test_a_thin_arm_of_your_own_totals_reads_as_the_same_users_do(arm, values, empty):
    """One metric is thin in one arm; the other metric keeps its numbers."""
    held = {"c": [1.0, 0, 1, 1], "t": [0.0, 1, 1, 0]}
    thin = held | {arm: values}
    users = [(a, y, x) for a in held for y, x in zip_longest(held[a], thin[a])]
    users = pl.DataFrame(users, schema=["arm", "y", "x"], orient="row")
    metrics = [mean("y"), mean("x")]
    stated = [
        {
            "metric": name,
            "arm": a,
            "n": len(own),
            "mean": np.mean(own) if own else empty,
            "sd": np.std(own, ddof=1) if len(own) > 1 else empty,
        }
        for name, arms in (("y", held), ("x", thin))
        for a, own in arms.items()
    ]
    for given in (pl.DataFrame(stated), pd.DataFrame(stated)):
        found = incr.analyze(Summary.from_stats(given, metrics=metrics), control="c").rows
        skipped = [mean("y"), mean("x", missing="skip")]
        want = incr.analyze(users, arm="arm", control="c", metrics=skipped).rows
        assert [row.reason for row in found] == [row.reason for row in want]
        assert found[1].reason in ("no_values", "too_few_units")
        assert found[0].diff_se == pytest.approx(want[0].diff_se)


def test_a_conversion_of_nobody_reads_as_one_without_values(tmp_path):
    table = {"metric": ["y", "y", "x", "x"], "arm": ["c", "t"] * 2, "n": [5, 5, 5, 0]}
    table = pl.DataFrame(table | {"successes": [1, 2, 3, None]})
    held = Summary.from_stats(table, metrics=[conversion("y"), conversion("x")])
    held.save(tmp_path / "sums")
    for one in (held, incr.load(tmp_path / "sums"), held + held):
        assert [row.reason for row in incr.analyze(one, control="c").rows] == [None, "no_values"]


def test_a_mean_without_its_spread_costs_its_own_rows_alone(tmp_path):
    table = {"metric": ["y"] * 3, "arm": ["c", "t", "u"], "n": [50] * 3, "mean": [1.0, 2.0, 3.0]}
    held = Summary.from_stats(pl.DataFrame(table | {"sd": [1.0, None, 1.0]}), metrics=[mean("y")])
    held.save(tmp_path / "sums")
    for one in (held, incr.load(tmp_path / "sums"), held + held):
        t, u = incr.analyze(one, control="c").rows
        assert (t.reason, t.diff_se, u.reason) == ("unknown_spread", None, None)


def test_a_metric_without_any_spread_costs_its_own_rows_alone():
    table = {"metric": ["y", "y", "x", "x"], "arm": ["c", "t"] * 2, "n": [50] * 4}
    table = pl.DataFrame(table | {"mean": [1.0, 2.0] * 2, "sd": [None, None, 1.0, 1.0]})
    held = Summary.from_stats(table, metrics=[mean("y"), mean("x")])
    y, x = incr.analyze(held, control="c").rows
    assert (y.reason, x.reason) == ("unknown_spread", None) and x.diff_se


THIN = {"no_values": (0, None), "too_few_units": (1, None), "unknown_spread": (50, None)}


@pytest.mark.parametrize("arm", ["c", "t"])
@pytest.mark.parametrize("reason", THIN)
@pytest.mark.parametrize("role", ["primary", "secondary", "guardrail"])
def test_a_thin_total_counts_in_its_family_and_never_passes(role, reason, arm):
    """The others are judged as beside a metric that shows nothing, and at no looser a level."""
    margin = {"margin_diff": 0.5} if role == "guardrail" else {}
    metrics = [mean(name, role=role, better="higher", **margin) for name in "xyz"]
    metrics += [mean("main", role="primary", better="higher")]
    table = {"metric": [m.name for m in metrics for _ in "ct"], "arm": ["c", "t"] * 4}
    table |= {"n": [50] * 8, "mean": [5.0, 9.0, 5.0, 5.46, 5.0, 5.0, 5.0, 9.0], "sd": [1.0] * 8}
    (n, sd), at = THIN[reason], 4 + "ct".index(arm)
    thin = copy.deepcopy(table)
    thin["n"][at], thin["sd"][at] = n, sd
    thin["mean"][at] = 5.0 if n else None

    def found(held):
        counted = {"c": 60, "t": 60}
        summary = Summary.from_stats(pl.DataFrame(held), metrics=metrics, enrolled=counted)
        return incr.analyze(summary, control="c", design=SCHEDULED)

    x, y, z, main = found(thin).rows
    assert (z.reason, z.finding, z.p_value) == (reason, "unavailable", None) and not z.selected
    usual = found(table).rows
    for one, other in zip((x, y, main), (*usual[:2], usual[3]), strict=True):
        assert (one.p_value, one.finding, one.selected) == (
            other.p_value,
            other.finding,
            other.selected,
        )
        assert one.confidence == other.confidence
    verdict = found(thin).decision.verdict
    assert verdict == ("pass" if role == "secondary" else "not_evaluated")


@pytest.mark.parametrize("correction", ["fdr", "bonferroni"])
@pytest.mark.parametrize(("kept", "reason"), [(0, "no_values"), (1, "too_few_units")])
def test_a_thin_segment_of_a_summary_leaves_the_others_judged(kept, reason, correction):
    part = [(s, a, i) for s in ("apac", "eu", "us") for a in "ct" for i in range(60)]
    users = pl.DataFrame(part, schema=["land", "arm", "i"], orient="row").with_columns(
        y=pl.when((pl.col("land") == "us") & (pl.col("arm") == "t") & (pl.col("i") >= kept))
        .then(None)
        .otherwise(5.0 + pl.col("i") % 7 + 3 * (pl.col("arm") == "t"))
    )
    asked = {"metrics": [mean("y", missing="skip")], "arm": "arm", "control": "c"}
    summary = incr.summarize(users, **asked, by=["land"])
    asked |= {"by": "land", "segment_correction": correction}
    apac, eu, us = incr.analyze(summary, **asked).rows
    assert (us.reason, us.finding) == (reason, "unavailable") and not us.selected
    assert (apac.finding, eu.finding) == ("higher", "higher")


@pytest.mark.parametrize(
    ("units", "ones", "bound"),
    [
        (21_306, (2_262, 3_894), True),
        (2_000_000, (1_000_000, 1_050_000), True),  # shown below what the exact test itself tells
        (21_306, (2_262, 2_350), False),
    ],
)
def test_an_exact_p_value_that_is_only_a_bound_is_told_beside_the_table(units, ones, bound):
    metrics = [conversion(name, role="secondary") for name in "xy"]
    table = {"metric": ["x", "x", "y", "y"], "arm": ["c", "t"] * 2, "n": [units] * 4}
    held = Summary.from_stats(pl.DataFrame(table | {"successes": [*ones] * 2}), metrics=metrics)
    found = incr.analyze(held, control="c")
    assert (found.rows[0].p_value < 2.1e-9) is bound
    assert any(line.startswith("p_value:") for line in repr(found).splitlines()) is bound


def test_the_work_on_totals_grows_no_faster_than_the_metrics():
    def lines(count):
        """How many lines of `incr` run: the same on every machine, unlike the time."""
        metrics = [mean(f"m{i}", cap=9.0 if i % 2 else None) for i in range(count)]
        stated = [replace(metric, cap=None) for metric in metrics]
        table = pl.DataFrame([
            {"metric": one.name, "arm": arm, "n": 50, "mean": 1.0 + (arm == "t"), "sd": 1.0}
            for one in metrics
            for arm in "ct"
        ])  # fmt: skip
        users = pl.DataFrame(
            {"arm": ["c", "t"] * 4, **{m.name: [1.0, 2, 3, 4] * 2 for m in metrics}}
        )
        summed = incr.summarize(users, metrics=metrics, arm="arm", control="c")
        ran = 0

        def trace(frame, event, _):
            nonlocal ran
            if not frame.f_globals.get("__name__", "").startswith("increment."):
                return None
            ran += event == "line"
            return trace

        before = sys.gettrace()
        sys.settrace(trace)
        try:
            incr.analyze(Summary.from_stats(table, metrics=stated), control="c")
            incr.analyze(summed, control="c")
        finally:
            sys.settrace(before)
        return ran

    assert lines(160) < 4.4 * lines(40)


OWN = STATS | {"n": [500, 520], "mean": [10.0, 12.0], "sd": [4.0, 4.0]}
GOOD = mean("y", role="primary", better="higher")


@pytest.mark.parametrize(
    ("enrolled", "finding", "verdict"),
    [
        (None, "unavailable", "not_evaluated"),
        ({"c": 1000, "t": 1010}, "consistent", "pass"),
        ({"c": 1000, "t": 700}, "mismatch", "block"),  # though as many of each have a value
    ],
)
def test_arm_sizes_are_checked_on_the_units_you_counted(enrolled, finding, verdict):
    held = Summary.from_stats(pl.DataFrame(OWN), metrics=[GOOD], enrolled=enrolled)
    found = incr.analyze(held, control="c", design=SCHEDULED)
    assert found.sample_ratio.counts == (enrolled or {})
    assert (found.sample_ratio.finding, found.decision.verdict) == (finding, verdict)
    assert (found.rows[0].n_control, found.rows[0].n_treatment) == (500, 520)
    twice = incr.analyze(held + held, control="c", design=SCHEDULED).sample_ratio.counts
    assert twice == {arm: 2 * units for arm, units in (enrolled or {}).items()}


def test_an_arm_you_counted_and_gave_no_row_has_no_value():
    enrolled = {"c": 1000, "t": 1010, "x": 990, "z": 0}
    held = Summary.from_stats(pl.DataFrame(OWN), metrics=[GOOD], enrolled=enrolled)
    reasons = {row.arm: row.reason for row in incr.analyze(held, control="c").rows}
    assert reasons == {"t": None, "x": "no_values", "z": "no_units"}
    assert {row.reason for row in incr.analyze(held, control="x").rows} == {"no_values", "no_units"}


@pytest.mark.parametrize(
    ("enrolled", "code"),
    [
        ([500, 520], "invalid_option"),
        ({"c": 500}, "invalid_option"),
        ({"c": 500, "t": 520.0}, "invalid_option"),
        ({"c": 500, "t": -1}, "invalid_option"),
        ({"c": 500, "t": 520, "(unassigned)": 3}, "invalid_option"),
        ({"c": 500, "t": 519}, "impossible_moments"),
    ],
)
def test_counts_that_do_not_fit_the_statistics_are_refused(enrolled, code):
    with pytest.raises(IncrementError) as caught:
        Summary.from_stats(pl.DataFrame(OWN), metrics=[GOOD], enrolled=enrolled)
    assert (caught.value.code, caught.value.field) == (code, "enrolled")


@pytest.mark.parametrize(
    ("held", "column", "number"),
    [
        (STATS, "sd", 7.3e200),
        (STATS, "successes", 73),
        (COUNTS | {"n": [73, 73]}, "successes", 7325),
    ],
)
def test_a_refusal_tells_the_row_and_what_is_wrong_but_no_number(held, column, number):
    make = conversion if held is not STATS else mean
    table = pl.DataFrame(held | {column: [held.get(column, [None])[0], number]}, strict=False)
    with pytest.raises(IncrementError) as caught:
        Summary.from_stats(table, metrics=[make("y")])
    error = caught.value
    assert (error.value, error.details) == (column, {"metric": "y", "arm": "t"})
    assert error.reason and "73" not in str(error)


@pytest.mark.parametrize(
    ("wanted", "code", "field"),
    [
        (spec(quantile("past", 0.5)), "unsupported", "metrics"),
        (LOOK, "unsupported", "sequential"),
        (spec(mean("past", missing="skip")), "unknown_metric", "metrics"),
        (spec(Y, unit="user"), "conflicting_option", "unit"),
        (spec(Y, design=STORES), "conflicting_option", "cluster"),
    ],
)
def test_a_summary_refuses_what_it_does_not_hold(wanted, code, field):
    held = summary_of(USERS, spec(Y))
    with pytest.raises(IncrementError) as caught:
        read(held, wanted)
    assert (caught.value.code, caught.value.field) == (code, field)


def test_a_summary_knows_its_control_unless_the_analysis_names_another():
    held = summary_of(USERS, spec(Y))
    assert incr.analyze(held).rows == incr.analyze(held, control="c").rows
    assert incr.analyze(held, control="t").rows[0].control_arm == "t"
    parts = [summary_of(part, spec(Y)) for part in USERS.iter_slices(3)]
    assert read(parts[0] + parts[1], Spec()).control == "c"
    other = summary_of(USERS[3:], spec(Y, control="t"))
    with pytest.raises(IncrementError) as caught:
        read(parts[0] + other, Spec())
    assert (caught.value.code, caught.value.field) == ("missing_option", "control")


def test_totals_saved_without_a_control_analyze_as_those_saved_with_one():
    table = big(600)
    named = {"arm": "arm", "unit": "user", "metrics": [mean("y"), conversion("k")], "by": "w"}
    held = incr.summarize(table, **named)
    assert held.control is None
    assert held == replace(incr.summarize(table, **named, control="c"), control=None)
    told = incr.analyze(table, control="c", **named).rows
    found = incr.analyze(held, control="c", by="w").rows
    assert len(found) == len(told) and len(found) > 0
    for one, other in zip(found, told, strict=True):
        assert one.effect == pytest.approx(other.effect, rel=1e-9)
        assert one.effect_lower == pytest.approx(other.effect_lower, rel=1e-9)
        assert one.effect_upper == pytest.approx(other.effect_upper, rel=1e-9)
    with pytest.raises(IncrementError) as caught:
        incr.analyze(held)
    assert (caught.value.code, caught.value.field) == ("missing_option", "control")


def test_parts_that_do_not_make_one_whole_are_not_added():
    own_mean = spec(mean("store", covariate="past", covariate_missing="mean"))
    parts = [summary_of(part, own_mean) for part in USERS.iter_slices(3)]
    for one, other in (parts, [parts[0], summary_of(USERS, spec(Y))]):
        with pytest.raises(IncrementError) as caught:
            one + other
        assert caught.value.field == "summary"


# A summary in a file

ALL = [mean("past", missing="skip"), ratio("spend", "visits", missing="zero"), conversion("k")]
BOUGHT = USERS.with_columns(k=pl.col("bought").fill_null(value=False))


def warehouse():
    """Exposures and events in a warehouse, whose summary holds days."""
    con, on = connect(), pl.date(2025, 1, 1) + pl.duration(days=pl.col("n") % 3)
    users = pl.DataFrame({"n": range(200)}).with_columns(user=pl.format("person-{}", "n"), at=on)
    users = users.with_columns(arm=pl.col("n") % 2, plan=pl.format("p{}", pl.col("n") % 5 % 2))
    bought = users.select("user", ts=on + pl.duration(days=1), amount=(pl.col("n") * 7 % 11) + 1.0)
    other = bought.head(1).with_columns(user=pl.lit("nobody"), ts=pl.lit(date(2025, 1, 8)))
    con.create_table("log", users.to_arrow())
    con.create_table("events", pl.concat([bought, other]).to_arrow())
    events = incr.measure.Events(con.table("events"), time="ts")
    return incr.Exposures(
        con.table("log"),
        unit="user",
        arm="arm",
        exposed="at",
        start="2025-01-01",
        end="2025-01-04",
        observed_through="2025-01-08",
        measures={"spent": incr.measure.total(events, "amount", missing="zero")},
    )


def of_days(**given):
    metrics = [mean("spent")]
    return incr.summarize(warehouse(), metrics=metrics, control=0, trend="cumulative", **given)


ENCOURAGED = incr.Encouragement(uptake="k")
SUMMARIES = {
    "by segment": (lambda: summary_of(BOUGHT, spec(*ALL), ["plan", "store"]), {"by": "plan"}),
    "all together": (lambda: summary_of(BOUGHT, spec(*ALL), ["plan", "store"]), {}),
    "clusters": (lambda: summary_of(BOUGHT, spec(Y, design=STORES)), {"design": STORES}),
    "limits": (lambda: summary_of(BOUGHT, spec(mean("store", cap=3, floor=2))), {}),
    "uptake": (lambda: summary_of(BOUGHT, spec(Y, design=ENCOURAGED)), {"design": ENCOURAGED}),
    "a covariate without a value": (
        lambda: summary_of(
            BOUGHT.with_columns(past=pl.lit(None, dtype=pl.Float64)),
            spec(
                mean("store", covariate="past", covariate_missing="mean"), mean("store", name="n")
            ),
        ),
        {},
    ),
    "your own": (
        lambda: Summary.from_stats(
            pl.DataFrame(OWN), metrics=[GOOD], enrolled={"c": 600, "t": 600}
        ),
        {"design": SCHEDULED},
    ),
    "days": (of_days, {"control": 0, "trend": "cumulative"}),
    "days by segment": (
        lambda: of_days(by="plan"),
        {"control": 0, "trend": "cumulative", "by": "plan"},
    ),
}


@pytest.mark.parametrize("kind", SUMMARIES)
def test_a_saved_summary_gives_the_rows_of_the_summary(kind, tmp_path):
    make, given = SUMMARIES[kind]
    held, given = make(), {"control": "c"} | given
    held.save(tmp_path / "saved")
    loaded = incr.load(tmp_path / "saved")
    assert loaded == held and loaded != replace(held, control="another")
    found, wanted = (incr.analyze(one, **given) for one in (loaded, held))
    assert found.rows and found.rows == wanted.rows
    assert (found.decision, found.sample_ratio) == (wanted.decision, wanted.sample_ratio)
    assert [note.code for note in found.notes] == [note.code for note in wanted.notes]
    written = (tmp_path / "saved").read_text()
    assert "person-" not in written and not any(f'"{unit}"' in written for unit in USERS["user"])


@pytest.mark.integration
def test_units_left_out_are_counted_among_the_triggered_ones():
    data = warehouse()
    events = data.measures["spent"].events
    # What fires the trigger is not itself an outcome, so the outcomes come a day later.
    later = replace(events, table=events.table.mutate(ts=ibis._.ts + ibis.interval(days=1)))
    large = incr.measure.average(later, "amount", where=ibis._.amount > 8.0, missing="zero")
    many = incr.measure.occurred(events, where=ibis._.amount > 6.0)
    data = replace(data, measures={"large": large}, trigger=many)
    found = incr.analyze(data, metrics=[mean("large")], control=0)
    (note,) = (note for note in found.notes if note.code == "values_skipped")
    fired = [n for n in range(200) if n * 7 % 11 + 1 > 6]
    gone = [n for n in fired if n * 7 % 11 + 1 <= 8]
    for name, held in (("units", fired), ("missing", gone)):
        assert note.details[name] == {str(arm): sum(n % 2 == arm for n in held) for arm in (0, 1)}
    daily = incr.analyze(data, metrics=[mean("large")], control=0, trend="daily")
    assert "values_skipped" not in {note.code for note in daily.notes}  # they count on their days


@pytest.mark.integration
def test_a_summary_prints_what_it_holds_and_no_sums():
    split = SUMMARIES["by segment"][0]()
    assert (
        repr(split)
        == "Summary(past, spend/visits, k; c 3 units, t 3 units; also by plan; also by store)"
    )
    stores = SUMMARIES["clusters"][0]()
    assert repr(stores) == "Summary(past; c 3 units in 2 clusters, t 3 units in 2 clusters)"
    own = Summary.from_stats(pl.DataFrame(OWN), metrics=[GOOD])
    assert repr(own) == "Summary(y; c 500 units with a value, t 520 units with a value)"
    assert repr(of_days()) == "Summary(spent; 0 100 units, 1 100 units; also cumulative by day)"
    many = summary_of(MANY, spec(*(mean("store", name=f"m{at}") for at in range(21)), arm="user"))
    assert repr(many) == "Summary(21 metrics; 24 arms)"


def test_saved_parts_add_up(tmp_path):
    for at, part in enumerate(BOUGHT.iter_slices(3)):
        summary_of(part, spec(*ALL)).save(tmp_path / f"{at}")
    added = incr.load(tmp_path / "0") + incr.load(tmp_path / "1")
    whole = incr.analyze(BOUGHT, spec(*ALL)).rows
    assert [row.diff for row in incr.analyze(added, control="c").rows] == pytest.approx(
        [row.diff for row in whole]
    )


def test_the_units_that_wait_are_kept_in_the_file(tmp_path):
    gaps = summary_of(USERS, spec(mean("spend", missing="skip"), design=STORES))
    waiting = {Slice("spend", "c"): 1, Slice("spend", "t"): 0}
    replace(gaps, waiting=waiting).save(tmp_path / "saved")
    assert incr.load(tmp_path / "saved").waiting == waiting
    replace(gaps, waiting={Slice("spend", "c"): 2}).save(tmp_path / "saved")
    with pytest.raises(IncrementError):  # only one unit is without a value
        incr.load(tmp_path / "saved")


def sums_with(at=0, **given):
    """A change to the moments of the first metric and arm."""
    return lambda saved: saved["body"]["moments"][at][1].update(given)


def body_with(**given):
    return lambda saved: saved["body"].update(given)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda saved: saved.update(format=99), "stale_artifact"),
        (lambda saved: saved.update(holds="result"), "unreadable"),
        (body_with(colour="red"), "unreadable"),
        (body_with(moments=[]), "unreadable"),
        (body_with(metrics=[{"kind": "mean", "column": "y", "name": "other"}]), "unreadable"),
        (body_with(metrics=[{"kind": "mean", "column": "z", "name": "y"}]), "unreadable"),
        (lambda saved: saved["body"]["moments"].pop(), "unreadable"),
        (lambda saved: saved["body"]["moments"].append(saved["body"]["moments"][0]), "unreadable"),
        (
            lambda saved: saved["body"]["moments"][0].__setitem__(0, ["y", "z", None, None]),
            "unreadable",
        ),
        (lambda saved: saved["body"]["moments"][0].__setitem__(0, ["y", "c"]), "unreadable"),
        (
            lambda saved: saved["body"]["moments"][0].__setitem__(0, ["y", "c", "p", None]),
            "unreadable",
        ),
        (lambda saved: saved["body"]["arms"].update(unchecked="shy"), "unreadable"),
        (sums_with(n=2.5), "unreadable"),
        (sums_with(n=-1), "unreadable"),
        (sums_with(successes=9999), "unreadable"),
        (sums_with(ref=[1.0, 2.0]), "unreadable"),
        (sums_with(c2=[[-1.0]]), "unreadable"),
        (sums_with(c1=["0"]), "unreadable"),
        (body_with(waiting=[[["y", "c", None, None], 1]]), "unreadable"),  # all have a value
        (body_with(waiting=[[["z", "c", None, None], 0]]), "unreadable"),
    ],
)
def test_a_damaged_summary_is_refused(change, code, tmp_path):
    path = tmp_path / "saved"
    summary_of(big(50), spec(mean("y"))).save(path)
    saved = json.loads(path.read_text())
    change(saved)
    path.write_text(json.dumps(saved))
    with pytest.raises(IncrementError) as caught:
        incr.load(path)
    assert caught.value.code == code and caught.value.route


PLAIN = {"kind": "mean", "column": "y", "name": "y"}
FILLED = {"covariate": "x", "covariate_missing": "mean"}


@pytest.mark.parametrize(
    ("made", "edited"),
    [
        ({}, {"kind": "conversion"}),
        ({}, {"kind": "ratio", "denominator": "x"}),
        ({}, {"kind": "quantile", "q": 0.5}),
        ({}, {"kind": "odd"}),
        ({}, {"column": "x"}),
        ({}, {"covariate": "x"}),
        ({}, {"cap": 5.0}),
        ({}, {"floor": 1.0}),
        ({}, {"days": 3}),
        ({}, {"role": "odd"}),
        ({}, {"better": 3}),
        ({}, {"margin_lift": "a"}),
        ({"cap": 5.0}, {"cap": None}),
        ({"missing": "skip"}, {"missing": "refuse"}),
        (FILLED, {"covariate": None, "covariate_missing": None}),
        (FILLED, {"covariate": ["x", "y2"]}),
        (FILLED, {"covariate_missing": "refuse"}),
        (FILLED, {"covariate_missing": "indicator"}),
    ],
)
def test_a_summary_whose_metric_was_edited_is_refused(made, edited, tmp_path):
    """Its sums are not those of the metric it names; a bare error in the analysis would say less."""
    at, path = np.arange(60), tmp_path / "saved"
    table = pl.DataFrame({"arm": np.where(at % 2 == 1, "t", "c"), "y": at % 7 + 1.0, "x": at % 5.0})
    if made:
        table = table.with_columns(
            pl.when(at > 3).then(name).alias(name)
            for name in (("y",) if "missing" in made else ("x",))
        )
    given = {name: value for name, value in made.items() if value is not None}
    incr.summarize(table, arm="arm", control="c", metrics=[mean("y", **given)]).save(path)
    assert incr.load(path)
    saved = json.loads(path.read_text())
    metric = PLAIN | made | edited
    saved["body"]["metrics"] = [{name: one for name, one in metric.items() if one is not None}]
    path.write_text(json.dumps(saved))
    with pytest.raises(IncrementError) as caught:
        incr.load(path)
    assert caught.value.code == "unreadable" and caught.value.route


def test_how_a_saved_metric_is_judged_may_be_edited(tmp_path):
    """The sums are the same whatever its role is."""
    path = tmp_path / "saved"
    summary_of(big(50), spec(mean("y"))).save(path)
    saved = json.loads(path.read_text())
    saved["body"]["metrics"] = [PLAIN | {"role": "primary", "better": "higher"}]
    path.write_text(json.dumps(saved))
    assert incr.analyze(incr.load(path), control="c").rows[0].role == "primary"
