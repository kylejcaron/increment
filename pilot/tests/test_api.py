"""The public surface of incr: refusals, dataframe libraries, breakdowns, row order and result frames."""

import math
import pickle

import incr
import narwhals as nw
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

# Eighteen units: three per arm and country, arms interleaved so no library sees them grouped.
DATA = {
    "unit": list(range(18)),
    "arm": ["b", "c", "a"] * 6,
    "country": ["us"] * 9 + ["de"] * 9,
    "site": ["web"] * 18,
    "revenue": [9.5, 12.0, 8.0, 11.5, 14.0, 7.5, 10.0, 13.5, 9.0]
    + [6.5, 9.0, 5.0, 8.0, 7.5, 6.0, 7.0, 10.5, 4.5],
    "visits": [3, 4, 2, 5, 4, 3, 2, 6, 4, 2, 3, 1, 4, 2, 3, 2, 5, 2],
    "bought": [True, True, False, False, True, True, True, False, False] * 2,
    "before": [8.0, 9.5, 8.5, 10.0, 11.0, 7.0, 9.0, 10.5, 9.5]
    + [6.0, 7.5, 5.5, 7.0, 6.5, 6.5, 6.0, 8.5, 5.0],
}
METRICS = [
    incr.mean("revenue", covariate="before"),
    incr.ratio("revenue", "visits"),
    incr.conversion("bought"),
]
LIBRARIES = {"polars": pl.DataFrame, "pandas": pd.DataFrame, "pyarrow": pa.table}
DEFAULT = ["metric", "segment", "arm", "n_control", "n_treatment", "control", "treatment"]
DEFAULT += ["lift", "lift_lower", "lift_upper", "p_value", "reason"]
FULL = DEFAULT + ["control_arm", "diff", "diff_lower", "diff_upper", "diff_se", "diff_df", "level"]
PUBLIC = "mean ratio conversion summarize estimate analyze sample_size power mde".split()
PUBLIC += "Metric Moments Summary Estimate Interval Result Baseline Plan".split()
PUBLIC += "Experiment total count occurred".split()
PUBLIC += "retention quantile custom Randomized Encouragement Observational".split()
PUBLIC += "Sequential Spec load".split()
ERRORS = "IncrError InvalidArgument InvalidDefinition InvalidData Unsupported OutOfRange".split()
ERRORS += "StaleArtifact InternalError".split()


def analyze(data=None, *metrics, **changes):
    """Analyze DATA, or another table, with revenue against arm a unless the row says otherwise."""
    metrics = list(metrics) or [incr.mean("revenue")]
    arguments = {"arm": "arm", "control": "a", "metrics": metrics} | changes
    return incr.analyze(pl.DataFrame(DATA) if data is None else data, **arguments)


def changed(column, value):
    """DATA with the first value of one column replaced."""
    return pl.DataFrame(DATA | {column: [value, *DATA[column][1:]]}, strict=False)


def approx(rows):
    """Rows of to_dicts() to compare within floating-point tolerance."""
    close = pytest.approx
    return [{k: close(v, rel=1e-12) if type(v) is float else v for k, v in r.items()} for r in rows]


def test_default_names():
    metrics = [*METRICS, incr.mean("revenue", name="arpu")]
    assert [metric.name for metric in metrics] == ["revenue", "revenue/visits", "bought", "arpu"]
    assert [metric.kind for metric in METRICS] == ["mean", "ratio", "conversion"]
    assert METRICS[0].columns == ("revenue", "before") and METRICS[0].adjusted
    assert METRICS[1].columns == ("revenue", "visits") and not METRICS[1].adjusted


Argument, Data, NAN, INF = incr.InvalidArgument, incr.InvalidData, math.nan, math.inf
FIVE = incr.Moments(5, (0.0,), (5.0,), ((9.0,),))
MISSPELT = {("Revenue", None, "a"): FIVE, ("Revenue", None, "b"): FIVE}
MISSPELT = incr.Summary((incr.mean("revenue"),), None, ("a", "b"), (None,), MISSPELT)
REFUSALS = [
    # code, class, field, call
    ("unknown_column", Argument, "arm", lambda: analyze(arm="group")),
    ("unknown_column", Argument, "by", lambda: analyze(by="region")),
    ("unknown_column", Argument, "unit", lambda: analyze(unit="user")),
    (
        "unknown_column",
        Argument,
        "metrics",
        lambda: analyze(None, incr.mean("site", covariate="p")),
    ),
    ("unknown_control", Argument, "control", lambda: analyze(control="z")),
    ("invalid_option", Argument, "alternative", lambda: analyze(alternative="both")),
    ("invalid_option", Argument, "alpha", lambda: analyze(alpha="0.05")),
    ("invalid_option", Argument, "metrics", lambda: analyze(metrics=[])),
    ("invalid_option", Argument, "metrics", lambda: analyze(metrics=incr.mean("revenue"))),
    ("invalid_option", Argument, "metrics", lambda: analyze(metrics=["revenue"])),
    ("invalid_option", Argument, "by", lambda: analyze(by="arm")),
    (
        "invalid_option",
        Argument,
        "data",
        lambda: analyze(pd.concat([pd.DataFrame(DATA)] * 2, axis=1)),
    ),
    ("invalid_option", Argument, "summary", lambda: incr.estimate(MISSPELT, control="a")),
    ("invalid_option", Argument, "summary", lambda: incr.estimate(DATA, control="a")),
    ("invalid_option", Argument, "detail", lambda: analyze().to_dicts(detail="all")),
    ("invalid_option", Argument, "detail", lambda: analyze().to_frame(detail="all")),
    ("invalid_option", Argument, "backend", lambda: analyze().to_frame(backend="r")),
    ("duplicate_metric_name", Argument, "metrics", lambda: analyze(None, *METRICS, *METRICS)),
    ("missing_values", Data, "revenue", lambda: analyze(changed("revenue", None))),
    ("missing_values", Data, "revenue", lambda: analyze(changed("revenue", NAN))),
    ("missing_values", Data, "revenue", lambda: analyze(changed("revenue", INF))),
    ("missing_values", Data, "visits", lambda: analyze(changed("visits", None), METRICS[1])),
    ("missing_values", Data, "before", lambda: analyze(changed("before", None), METRICS[0])),
    ("missing_values", Data, "visits", lambda: analyze(changed("visits", NAN), arm="visits")),
    ("missing_values", Data, "visits", lambda: analyze(changed("visits", NAN), by="visits")),
    ("missing_values", Data, "arm", lambda: analyze(changed("arm", None))),
    ("missing_values", Data, "country", lambda: analyze(changed("country", None), by="country")),
    ("not_numeric", Data, "country", lambda: analyze(None, incr.mean("country"))),
    ("not_binary", Data, "visits", lambda: analyze(None, incr.conversion("visits"))),
    ("duplicate_units", Data, "country", lambda: analyze(unit="country")),
    ("too_few_arms", Data, "site", lambda: analyze(arm="site", control="web")),
    ("unsupported", incr.Unsupported, "data", lambda: analyze(DATA)),
    ("unsupported", incr.Unsupported, "data", lambda: analyze(pl.LazyFrame(DATA))),
    ("out_of_range", incr.OutOfRange, "alpha", lambda: analyze(alpha=1.0)),
    ("out_of_range", incr.OutOfRange, "alpha", lambda: analyze(control="z", alpha=0.0)),
]


@pytest.mark.parametrize("code, kind, field, call", REFUSALS)
def test_refusal(code, kind, field, call):
    with pytest.raises(incr.IncrError) as refusal:
        call()
    error = refusal.value
    assert (type(error), error.code, error.field) == (kind, code, field)
    assert error.route


def test_refusal_names_what_is_present():
    with pytest.raises(incr.InvalidArgument) as column:
        analyze(arm="group")
    assert tuple(column.value.allowed) == tuple(DATA)
    with pytest.raises(incr.InvalidArgument) as control:
        analyze(control="z")
    assert tuple(control.value.allowed) == ("a", "b", "c")


@pytest.mark.parametrize("detail", ["default", "full"])
def test_libraries_agree(detail):
    results = {
        name: incr.analyze(table(DATA), arm="arm", control="a", metrics=METRICS, by="country")
        for name, table in LIBRARIES.items()
    }
    want = results["polars"].to_dicts(detail)
    assert len(want) == 12 and all(row["reason"] is None for row in want)
    for name, table in LIBRARIES.items():
        assert results[name].to_dicts(detail) == approx(want)
        assert isinstance(results[name].to_frame(detail), type(table(DATA)))


def test_integers_are_numbers_and_zero_one_is_binary():
    numbers = {"visits": list(map(float, DATA["visits"])), "bought": list(map(int, DATA["bought"]))}
    for table in LIBRARIES.values():
        got = analyze(table(DATA | numbers), *METRICS)
        assert got.to_dicts("full") == approx(analyze(None, *METRICS).to_dicts("full"))


def test_unit_column_changes_nothing():
    assert analyze(unit="unit").rows == analyze().rows


def test_breakdown_row_is_the_filtered_analysis():
    table = pl.DataFrame(DATA)
    options = {"control": "b", "alternative": "greater"}
    rows = analyze(table, *METRICS, by="country", **options).to_dicts("full")
    for segment in ("de", "us"):
        alone = analyze(table.filter(pl.col("country") == segment), *METRICS, **options)
        got = [row | {"segment": None} for row in rows if row["segment"] == segment]
        assert len(got) == 6 and got == approx(alone.to_dicts("full"))


def test_row_order():
    metrics = [incr.conversion("bought"), incr.mean("revenue", name="arpu")]
    result = analyze(metrics=metrics, by="country", control="b")
    assert len(result) == 8 and list(result) == list(result.rows)
    assert [(row.metric, row.segment, row.arm, row.control) for row in result] == [
        (metric, segment, arm, "b")
        for metric in ("bought", "arpu")
        for segment in ("de", "us")
        for arm in ("a", "c")
    ]


@pytest.mark.parametrize("backend", LIBRARIES)
def test_frame_columns(backend):
    result = analyze(metrics=METRICS, alpha=0.1)
    for detail, names in {"default": DEFAULT, "full": FULL}.items():
        frame = result.to_frame(detail=detail, backend=backend)
        assert list(getattr(frame, "column_names", frame.columns)) == names
        assert [list(row) for row in result.to_dicts(detail=detail)] == [names] * 6
    lifts = nw.from_native(result.to_frame(backend=backend))["lift"].to_list()
    assert lifts == pytest.approx([row.lift for row in result], rel=1e-12)
    full = result.to_dicts("full")[0]
    assert (full["control_arm"], full["arm"], full["segment"]) == ("a", "b", None)
    assert full["level"] == pytest.approx(0.9)
    assert full["diff_lower"] < full["diff"] < full["diff_upper"]
    assert full["lift_lower"] < full["lift"] < full["lift_upper"]
    assert full["diff"] == pytest.approx(full["treatment"] - full["control"])


@pytest.mark.parametrize("backend", LIBRARIES)
def test_arm_with_one_unit_is_unavailable(backend):
    table = LIBRARIES[backend]({name: values[:5] for name, values in DATA.items()})
    result = analyze(table, metrics=METRICS, control="b")
    assert [(row.arm, row.n_treatment, row.reason) for row in result if row.metric == "bought"] == [
        ("a", 1, "too_few_units"),
        ("c", 2, None),
    ]
    frame = result.to_frame()
    lifts = nw.from_native(frame)["lift"].to_list()
    assert isinstance(frame, type(table)) and len(lifts) == 6
    assert [lift is None or math.isnan(lift) for lift in lifts] == [True, False] * 3


def test_arm_labels_of_several_types_are_ordered():
    labels = {"a": 2.5, "b": "b", "c": 1}
    table = pd.DataFrame(DATA | {"arm": [labels[arm] for arm in DATA["arm"]]})
    result, same = analyze(table, control="b"), analyze(control="b")
    assert [row.arm for row in result] == [1, 2.5]
    assert [row.lift for row in result] == pytest.approx([row.lift for row in same][::-1])
    for backend in LIBRARIES:
        frame = nw.from_native(result.to_frame("full", backend=backend))
        assert (
            frame["arm"].to_list() == ["1", "2.5"] and frame["control_arm"].to_list() == ["b"] * 2
        )


def test_segment_without_an_arm_is_unavailable():
    table = pl.DataFrame(DATA).filter((pl.col("country") == "us") | (pl.col("arm") != "c"))
    rows = analyze(table, by="country").rows
    assert [(row.segment, row.arm, row.n_treatment, row.reason) for row in rows] == [
        ("de", "b", 3, None),
        ("de", "c", 0, "too_few_units"),
        ("us", "b", 3, None),
        ("us", "c", 3, None),
    ]


def test_summary_built_by_hand():
    summary = incr.summarize(pl.DataFrame(DATA), arm="arm", metrics=METRICS[:1])
    assert (summary.arms, summary.segments, summary.by) == (("a", "b", "c"), (None,), None)
    by_hand = incr.Summary(summary.metrics, None, summary.arms, (None,), dict(summary.moments))
    result = incr.estimate(by_hand, control="a")
    assert result.rows == analyze(metrics=METRICS[:1]).rows
    assert len(result.to_frame()) == 2


def test_errors_pickle():
    fields = {"field": "f", "value": 1, "allowed": (1, 2), "route": "r", "reason": "why"}
    errors = [getattr(incr, name)("code", **fields) for name in ERRORS[:-1]]
    for error in [*errors, incr.InternalError("broken")]:
        copy = pickle.loads(pickle.dumps(error))
        assert type(copy) is type(error) and copy.args == error.args and vars(copy) == vars(error)
    assert vars(errors[0]) == {"code": "code"} | fields


def test_public_names():
    assert sorted(incr.__all__) == sorted(PUBLIC + ERRORS)
    assert all(hasattr(incr, name) for name in incr.__all__)
