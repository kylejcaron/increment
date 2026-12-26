"""A statistic of your own: what the function is given, what its answer becomes, what is refused."""

import datetime
import math
from fractions import Fraction

import incr
import numpy as np
import polars as pl
import pytest

ARMS = ["c", "b", "c", "a", "b", "c", "a"]
UNITS = pl.DataFrame(
    {
        "user": [f"u{at}" for at in range(7)],
        "arm": ARMS,
        "half": ["x", "x", "y", "x", "y", "x", "y"],
        "y": [1.0, 5.0, 2.0, 8.0, 7.0, 4.0, None],
    }
)
FULL = {"estimate": 0.5, "p_value": 0.2, "lower": 0.0, "upper": 1.0, "confidence": 0.9}


def analyze(fn, data=UNITS, takes="arms", missing="zero", **given):
    given = {"arm": "arm", "control": "c", "unit": "user"} | given
    metric = incr.custom("y", fn, name="own", takes=takes, missing=missing)
    return incr.analyze(data, metrics=[metric], **given)


def answered(answer):
    """The row of arm b when the function gives this answer."""
    return analyze(lambda treatment, control: answer).row(arm="b")


def gap(treatment, control):
    return {"estimate": treatment.mean() - control.mean()}


# What the function is given


@pytest.mark.parametrize("library", ["polars", "pandas", "pyarrow"])
@pytest.mark.parametrize(("missing", "last"), [("zero", [8.0, 0.0]), ("skip", [8.0])])
def test_two_arms_are_arrays_in_the_tables_order_without_missing_values(library, missing, last):
    data = {"polars": UNITS, "pandas": UNITS.to_pandas(), "pyarrow": UNITS.to_arrow()}[library]
    seen = {}

    def fn(treatment, control):
        assert (treatment.dtype, treatment.ndim) == (np.float64, 1)
        seen[tuple(treatment)] = tuple(control)
        return gap(treatment, control)

    result = analyze(fn, data, missing=missing)
    control = (1.0, 2.0, 4.0)
    assert seen == {tuple(last): control, (5.0, 7.0): control}
    a, b = result.rows
    assert (a.arm, a.n_control, a.n_treatment) == ("a", 3, len(last))
    assert b.effect == pytest.approx(6.0 - 7.0 / 3.0)
    assert (b.control, b.treatment) == (None, None)  # not the averages of the column


def test_a_function_may_change_its_arrays():
    def spoil(treatment, control):
        found = gap(treatment, control)
        treatment[:] = control[:] = -1.0
        return found

    assert analyze(spoil).rows == analyze(gap).rows


@pytest.mark.parametrize("named", [True, False])
def test_all_arms_come_at_once_with_their_units(named):
    seen = []

    def fn(units, control):
        seen.append({name: column.tolist() for name, column in units.items()})
        middle = {arm: np.median(units["value"][units["arm"] == arm]) for arm in ("a", "b")}
        return {arm: {"estimate": value} for arm, value in middle.items()} | (
            {} if control == "c" else {"wrong": {}}
        )

    result = analyze(fn, takes="units", missing="skip", unit="user" if named else None)
    kept = UNITS[:-1]
    units = {"arm": kept["arm"].to_list(), "value": kept["y"].to_list()}
    assert seen == [units | ({"unit": kept["user"].to_list()} if named else {})]
    assert [(row.arm, row.effect) for row in result.rows] == [("a", 8.0), ("b", 6.0)]


def test_control_may_be_any_arm():
    result = analyze(gap, control="a")
    assert {row.arm: row.effect for row in result.rows} == pytest.approx({"b": 2.0, "c": -5.0 / 3})


@pytest.mark.parametrize("takes", ["arms", "units"])
def test_each_segment_has_its_own_units(takes):
    def together(units, control):
        value, arm = units["value"], units["arm"]
        found = {one: gap(value[arm == one], value[arm == control]) for one in arm.tolist()}
        return {one: answer for one, answer in found.items() if one != control}

    fn = {"arms": gap, "units": together}[takes]
    split = analyze(fn, takes=takes, by="half")
    alone = [analyze(fn, UNITS.filter(half=half), takes=takes) for half in "xy"]
    assert [row.effect for row in split.rows] == [row.effect for one in alone for row in one.rows]
    assert [row.segment for row in split.rows] == ["x", "x", "y", "y"]
    assert {(row.selected, row.finding) for row in split.rows} == {(None, "reported")}


DAY = datetime.date(2026, 1, 1)
DAILY = pl.DataFrame(
    [
        ("c1", "c", -1, 0, 50.0),  # before anyone's
        ("c1", "c", 0, 0, 1.0),
        ("c1", "c", 1, 0, 2.0),
        ("c1", "c", 2, 0, 4.0),
        ("b1", "b", 0, 1, 9.0),  # before its exposure
        ("b1", "b", 1, 1, 5.0),
        ("b1", "b", 2, 1, None),
        ("a1", "a", 2, 2, 6.0),
    ],
    schema=["user", "arm", "day", "on", "y"],
    orient="row",
).with_columns(
    day=DAY + pl.duration(days="day"),
    on=DAY + pl.duration(days="on"),
)


@pytest.mark.parametrize(
    ("trend", "control", "b", "a"),
    [
        ("daily", [1.0, 2.0, 4.0], [None, 5.0, 0.0], [None, None, 6.0]),
        ("cumulative", [1.0, 3.0, 7.0], [None, 5.0, 5.0], [None, None, 6.0]),
        (None, [7.0], [5.0], [6.0]),
    ],
)
def test_each_day_has_the_units_exposed_by_then(trend, control, b, a):
    def both(treatment, control):
        ends = {"lower": 0.0, "upper": 99.0, "confidence": 0.5}
        return {"estimate": treatment.sum(), "control": control.sum(), **ends}

    metrics = [incr.custom("y", both, name=name, missing="zero") for name in ("own", "again")]
    days = {"unit": "user", "date": "day", "exposed": "on", "trend": trend}
    result = incr.analyze(DAILY, metrics=metrics, arm="arm", control="c", **days)
    for name in ("own", "again"):
        for arm, expected in (("a", a), ("b", b)):
            rows = [row for row in result.rows if (row.metric, row.arm) == (name, arm)]
            assert [row.effect for row in rows] == expected
            shown = [None if one is None else c for one, c in zip(expected, control, strict=True)]
            assert [row.control for row in rows] == shown
            assert [row.n_treatment for row in rows] == [int(one is not None) for one in expected]
            assert [row.reason == "no_units" for row in rows] == [one is None for one in expected]
            assert {row.finding for row in rows} == {"monitoring" if trend else "reported"}


def test_a_day_on_which_no_unit_counts_has_rows_without_numbers():
    rows = [("c1", "c", 0, 0), ("b1", "b", 0, 0), ("c1", "c", 1, 0), ("c2", "c", 2, 2)]
    data = pl.DataFrame(rows, schema=["user", "arm", "day", "on"], orient="row")
    metric = incr.custom("y", gap, days=1)
    days = {"unit": "user", "date": "day", "exposed": "on", "trend": "daily"}
    data = data.with_columns(
        y=2.0, day=DAY + pl.duration(days="day"), on=DAY + pl.duration(days="on")
    )
    given = {"metrics": [metric], "arm": "arm", "control": "c", **days}
    counts = [
        (row.n_control, row.n_treatment, row.effect) for row in incr.analyze(data, **given).rows
    ]
    assert counts == [(1, 1, 0.0), (0, 0, None), (1, 0, None)]


# What an answer becomes


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (FULL, None),
        ({"estimate": 0.5, "p_value": 0.2}, "not_stated"),
        ({"p_value": 1}, "not_stated"),
        ({name: FULL[name] for name in FULL if name != "p_value"}, None),
        ({name: FULL[name] for name in FULL if name != "estimate"}, "not_stated"),
        ({"estimate": Fraction(1, 2), "p_value": np.float32(0.0)}, "not_stated"),
        ({"estimate": 0.5, "p_value": None, "reason": "too few to test"}, "too few to test"),
        ({**FULL, "estimate": 0.0}, None),
        ({**FULL, "estimate": 1.0}, None),
        ({"estimate": 2.0, "p_value": 0.0, "lower": 2.0, "upper": 2.0, "confidence": 0.5}, None),
    ],
)
def test_the_row_shows_what_is_stated_and_concludes_nothing(answer, reason):
    row = answered(answer)
    shown = (row.effect, row.p_value, row.effect_lower, row.effect_upper, row.confidence)
    assert shown == tuple(map(answer.get, FULL)) and row.reason == reason
    assert (row.scale, row.finding) == ("own", "reported")
    assert (row.lift, row.diff, row.role, row.selected, row.alternative) == (None,) * 5


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ({"reason": "one unit"}, "one unit"),
        ({**FULL, "upper": math.inf}, "not_finite"),
        ({"estimate": math.nan, "p_value": 7.0}, "not_finite"),
        ({"estimate": 10**400}, "not_finite"),
        ({"estimate": math.nan, "reason": "no spread"}, "no spread"),
    ],
)
def test_a_row_without_an_answer_keeps_its_counts_and_reason(answer, reason):
    row = answered(answer)
    assert (row.effect, row.p_value, row.finding, row.reason) == (None, None, "unavailable", reason)
    assert (row.n_control, row.n_treatment, row.control) == (3, 2, None)


def test_the_arms_show_what_the_function_states():
    stated = {"control": 0.25, "treatment": 0.75}
    row = answered(FULL | stated)
    assert (row.control, row.treatment, row.effect, row.reason) == (0.25, 0.75, 0.5, None)
    row = answered(stated | {"reason": "too few to test"})
    assert (row.control, row.treatment, row.effect) == (0.25, 0.75, None)
    assert (row.finding, row.reason) == ("unavailable", "too few to test")
    row = answered(FULL | {"control": math.nan})
    assert (row.control, row.effect, row.reason) == (None, None, "not_finite")


def test_numpy_values_become_plain_ones():
    numbers = {name: np.float64(value) for name, value in FULL.items()}
    numbers |= {"control": np.float64(3.0), "treatment": np.int64(4)}
    row = answered(numbers | {"p_value": np.float32(0.25), "reason": np.str_("why")})
    shown = (row.effect, row.p_value, row.effect_lower, row.effect_upper, row.confidence)
    assert {type(value) for value in (*shown, row.control, row.treatment)} == {float}
    assert (type(row.reason), type(row.n_control)) == (str, int)


@pytest.mark.parametrize("takes", ["arms", "units"])
def test_an_empty_arm_is_not_asked_about(takes):
    def fn(first, second):
        if takes == "units":
            return dict.fromkeys({*first["arm"]} - {second}, {"estimate": 1.0})
        assert len(first) and len(second)
        return {"estimate": 1.0}

    given = {"takes": takes, "missing": "skip"}
    shares = incr.Randomized(allocation={"c": 1, "b": 1, "a": 1, "z": 1})
    result = analyze(fn, UNITS.filter((pl.col("arm") != "a") | pl.col("y").is_null()), **given)
    assert [row.reason for row in result.rows] == ["no_values", "not_stated"]
    result = analyze(
        fn, UNITS.filter(arm="c").vstack(UNITS.filter(arm="b")), design=shares, **given
    )
    assert {row.arm: row.reason for row in result.rows}["z"] == "no_units"
    split = analyze(
        fn, UNITS.filter((pl.col("arm") != "c") | (pl.col("half") == "x")), by="half", **given
    )
    assert {row.reason for row in split.rows if row.segment == "y"} == {"no_units"}
    empty = UNITS.with_columns(y=pl.when(arm="c").then(None).otherwise("y"))
    result = analyze(lambda *_: 1 / 0, empty, **given)
    assert [row.reason for row in result.rows] == ["no_values"] * 2
    assert [(row.n_control, row.n_treatment) for row in result.rows] == [(0, 1), (0, 2)]


def test_it_stands_beside_other_metrics_and_changes_none():
    others = [
        incr.mean("y", role="primary", better="higher", missing="zero"),
        incr.mean("user_age", role="secondary", better="higher"),
    ]
    data = UNITS.with_columns(user_age=pl.Series([31.0, 25.0, 40.0, 22.0, 60.0, 35.0, 28.0]))
    own = incr.custom("y", lambda *_: {"p_value": 1e-9}, name="own", missing="zero")
    given = {"arm": "arm", "control": "c"}
    without = incr.analyze(data, metrics=others, **given)
    beside = incr.analyze(data, metrics=[own, *others], **given)
    assert [row for row in beside.rows if row.metric != "own"] == list(without.rows)
    assert beside.decision == without.decision


# Refusals

GOOD = {"estimate": 1.0}
UNUSABLE = [
    (0.5, "arms"),
    (None, "arms"),
    ({}, "arms"),
    ({"level": 0.95, **GOOD}, "arms"),
    ({"reason": " "}, "arms"),
    ({"estimate": "1.5"}, "arms"),
    ({"estimate": True}, "arms"),
    ({"lower": 0.0, "upper": 1.0, "confidence": 0.9}, "arms"),
    ({"p_value": math.nextafter(1.0, 2.0)}, "arms"),
    ({"p_value": -5e-324}, "arms"),
    ({**GOOD, "lower": 0.0}, "arms"),
    ({**GOOD, "lower": 0.0, "upper": 2.0}, "arms"),
    ({**FULL, "confidence": 1.0}, "arms"),
    ({**FULL, "confidence": 0.0}, "arms"),
    ({**FULL, "estimate": math.nextafter(1.0, 2.0)}, "arms"),
    ({**FULL, "estimate": -5e-324}, "arms"),
    ({**FULL, "estimate": None, "lower": 2.0}, "arms"),
    ({"lower": 0.0, "upper": 1.0, "confidence": 0.9, "reason": "no estimate"}, "arms"),
    ({"control": 1.0, "treatment": 2.0}, "arms"),
    ({**GOOD, "control": "1.5"}, "arms"),
    (GOOD, "units"),
    (["a", "b"], "units"),
    ({"a": GOOD}, "units"),
    ({"a": GOOD, "b": GOOD, "c": GOOD}, "units"),
    ({"a": GOOD, "b": 0.5}, "units"),
]


@pytest.mark.parametrize(("answer", "takes"), UNUSABLE)
def test_an_answer_that_is_none_is_refused(answer, takes):
    with pytest.raises(incr.InvalidArgument) as raised:
        analyze(lambda *_: answer, takes=takes)
    error = raised.value
    assert (error.code, error.field, error.value) == ("unusable_statistic", "fn", "own")
    assert error.route


def test_a_misspelt_key_is_named_with_the_keys_there_are():
    with pytest.raises(incr.InvalidArgument) as raised:
        answered({"estimate": 1.0, "p_val": 0.2})
    assert "'p_val'" in str(raised.value) and "p_value" in raised.value.route
    with pytest.raises(incr.InvalidArgument) as raised:
        answered({f"user{at}": 1.0 for at in range(20)})  # units, which a refusal does not print
    assert "user" not in str(raised.value)


def test_an_error_in_the_function_says_where_and_keeps_the_data_out():
    def fails(treatment, control):
        if 7.0 in treatment:
            raise ValueError("cannot use u4")
        return GOOD

    with pytest.raises(incr.InvalidArgument) as raised:
        analyze(fails, by="half")
    error = raised.value
    assert error.code == "unusable_statistic" and "u4" not in str(error)
    assert (error.details["arm"], error.details["segment"]) == ("b", "y")
    assert isinstance(error.__context__, ValueError)


class Lottery:
    """A design of another unit."""

    kind = "lottery"


SPLIT = {"allocation": {"a": 1, "b": 1, "c": 1}, "scheme": "independent"}
LOOKS = {"sequential": incr.Sequential(method="exact"), "exposed": "on"}
REFUSED = [
    ("cluster", {"design": incr.Randomized(cluster="shop")}),
    ("design", {"design": Lottery()}),
    ("sequential", {"design": incr.Randomized(**SPLIT), **LOOKS}),
]


@pytest.mark.parametrize(("field", "given"), REFUSED)
def test_what_a_function_of_independent_units_does_not_fit_is_refused_without_data(field, given):
    with pytest.raises(incr.Unsupported) as raised:
        incr.Spec(metrics=[incr.custom("y", gap)], **given)
    assert (raised.value.code, raised.value.field) == ("unsupported", field)
    assert raised.value.route


def test_self_selected_units_are_refused_whichever_unit_says_so():
    for design in (incr.Observational(adjust=["age"]), incr.Encouragement(uptake="clicked")):
        with pytest.raises(incr.Unsupported):
            analyze(gap, object(), design=design)


def test_what_the_function_takes_is_one_of_two_words():
    with pytest.raises(incr.InvalidArgument) as raised:
        incr.custom("y", gap, takes="all")
    assert (raised.value.code, raised.value.field) == ("invalid_option", "takes")


def test_sums_cannot_serve_it():
    metric = incr.custom("y", gap, missing="zero")
    with pytest.raises(incr.Unsupported) as raised:
        incr.summarize(UNITS, arm="arm", control="c", metrics=[metric])
    assert raised.value.field == "metrics"
