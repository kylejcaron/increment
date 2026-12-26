"""The one call and what it gives back: rows, frames, the decision, the printed table, the file."""

import copy
import json
import pickle
import sys
from dataclasses import replace
from datetime import date
from types import ModuleType

import ibis
import incr
import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from incr import _units
from incr.cells import Cell, Effect, Key, Needs, Row
from incr.result import result_row

LIBRARIES = {"polars": pl.DataFrame, "pandas": pd.DataFrame, "pyarrow": pa.table}
DEFAULT = ["metric", "arm", "control", "treatment", "effect", "effect_lower", "effect_upper"]
DEFAULT += ["scale", "confidence", "p_value", "finding", "reason"]
FURTHER = ["control_arm", "n_control", "n_treatment", "lift", "lift_lower", "lift_upper", "diff"]
FURTHER += ["diff_lower", "diff_upper", "se", "df", "role", "alternative", "method", "selected"]
FURTHER += ["clusters_control", "clusters_treatment", "successes_control", "successes_treatment"]


def users(n=3000):
    """One row per user; b lifts spend and purchases, c changes nothing and holds one user."""
    draw = np.random.default_rng(4)
    arm = np.where(np.arange(n) % 2, "a", "b")
    arm[0] = "c"
    orders = draw.poisson(1.2 + 0.4 * (arm == "b"))
    return {
        "user": list(range(n)),
        "variant": arm.tolist(),
        "spend": (orders * draw.gamma(4.0, 3.0, n)).tolist(),
        "orders": orders.tolist(),
        "bought": (orders > 0).tolist(),
        "refund": (draw.random(n) < 0.03).tolist(),
    }


USERS = users()
METRICS = [incr.mean("spend"), incr.ratio("spend", "orders"), incr.conversion("bought")]
HALVES = incr.Randomized(allocation={"a": 0.5, "b": 0.5}, scheme="independent")
ROLES = [
    incr.mean("spend", role="primary", better="higher"),
    incr.conversion("refund", role="guardrail", better="lower", margin_diff=0.05),
    incr.conversion("bought", role="secondary", better="higher"),
]


def analyze(data=None, spec=None, **given):
    data = pl.DataFrame(USERS) if data is None else data
    given = given if spec else {"arm": "variant", "control": "a", "metrics": METRICS} | given
    return incr.analyze(data, spec, **given)


def decided(library=pl.DataFrame):
    pair = {name: values[1:] for name, values in USERS.items()}
    return analyze(library(pair), metrics=ROLES, design=HALVES)


def columns(frame):
    """A frame's columns as lists, an absent value None in every library."""
    frame = nw.from_native(frame)
    absent = {name: frame[name].is_null().to_list() for name in frame.columns}
    return {
        name: [
            None if gone or x != x else x for x, gone in zip(frame[name], absent[name], strict=True)
        ]
        for name in frame.columns
    }


# The frame


@pytest.mark.parametrize("library", LIBRARIES.values(), ids=LIBRARIES)
def test_a_result_comes_back_in_the_datas_own_library(library):
    result, same = analyze(library(USERS)), analyze()
    assert result.rows == same.rows
    assert isinstance(result.to_frame(), type(library(USERS)))
    assert list(columns(result.to_frame())) == DEFAULT
    assert list(columns(result.to_frame(detail="full"))) == DEFAULT + FURTHER
    for detail in ("default", "full"):
        for backend in LIBRARIES:
            frame = result.to_frame(detail=detail, backend=backend)
            assert columns(frame) == columns(same.to_frame(detail=detail))
            assert isinstance(frame, type(LIBRARIES[backend](USERS)))


def test_a_frames_types_do_not_depend_on_what_is_missing():
    """The arm of one user has no interval, and no row a cluster."""
    for held in (analyze(), analyze(metrics=METRICS[2:])):
        schema = held.to_frame("full").schema
        assert (schema["effect_lower"], schema["selected"]) == (pl.Float64, pl.Boolean)
        assert (schema["reason"], schema["clusters_control"]) == (pl.String, pl.Int64)


def test_rows_are_by_metric_then_arm_and_an_empty_cell_has_its_reason():
    result = analyze()
    assert [(row.metric, row.arm) for row in result.rows] == [
        (metric, arm) for metric in ("spend", "spend/orders", "bought") for arm in "bc"
    ]
    for row in result.to_frame().iter_rows(named=True):
        assert row["reason"] or None not in {**row, "reason": ""}.values()
    lone = result.row(metric="spend", arm="c")
    assert (lone.finding, lone.reason) == ("unavailable", "too_few_units")


def test_the_effect_is_the_trio_its_scale_names():
    result = decided()
    for name, scale in (("spend", "lift"), ("refund", "diff")):
        row = result.row(metric=name)
        assert (row.scale, row.effect) == (scale, getattr(row, scale))
        ends = getattr(row, f"{scale}_lower"), getattr(row, f"{scale}_upper")
        assert (row.effect_lower, row.effect_upper) == ends
        assert ends[0] < row.effect < ends[1]
    spend = result.row(metric="spend")
    assert spend.diff == pytest.approx(spend.treatment - spend.control)
    assert spend.lift == pytest.approx(spend.treatment / spend.control - 1)
    assert result.row(metric="refund").confidence == pytest.approx(0.90)


def keyed(**keys):
    """A result with a row of further keys, as segments, days and designs will give."""
    key = Key("spend", "b", **keys)
    row = Row(key=key, method="welch", lift=Effect(0.1, 0.05, 9.0, 0.0, 0.2, 0.95), p_value=0.04)
    more = result_row(replace(row, key=key._replace(arm="c"), extra={"posterior": 0.1}), "a")
    return replace(analyze(), rows=(result_row(row, "a"), more))


@pytest.mark.parametrize(
    ("keys", "moved"),
    [
        ({"segment": "eu"}, ["treatment"]),
        ({"segment": "eu", "date": date(2025, 1, 2)}, ["treatment", "p_value"]),
        ({"estimand": "itt"}, ["treatment"]),
    ],
)
def test_a_further_key_moves_a_column_to_full_detail(keys, moved, tmp_path):
    result = keyed(**keys)
    default = ["metric", *keys, "arm", *(name for name in DEFAULT[2:] if name not in moved)]
    assert len(default) == 12 and result.to_frame().columns == default
    assert result.to_frame("full").columns == [*default, *moved, *FURTHER, "posterior"]
    assert result.to_frame("full")["posterior"].to_list() == [None, 0.1]
    assert result.rows[1].posterior == 0.1 and not hasattr(result.rows[0], "posterior")
    assert result.row(arm="c", **keys) == result.rows[1]
    result.save(tmp_path / "saved")
    assert incr.load(tmp_path / "saved") == result


@pytest.mark.parametrize(
    ("keys", "code", "field"),
    [
        ({"metric": "sales"}, "unknown_metric", "metric"),
        ({"metric": "spend", "arm": "a"}, "invalid_option", "arm"),
        ({"metric": "spend"}, "missing_option", "arm"),
        ({"arm": "b"}, "missing_option", "metric"),
        ({"metric": "spend", "arm": "b", "segment": "eu"}, "invalid_option", "segment"),
    ],
)
def test_a_row_is_asked_for_by_keys_that_leave_one(keys, code, field):
    with pytest.raises(incr.InvalidArgument) as raised:
        analyze().row(**keys)
    assert (raised.value.code, raised.value.field) == (code, field) and raised.value.route


@pytest.mark.parametrize("given", [{"detail": "all"}, {"backend": "r"}])
def test_a_frame_that_cannot_be_made_is_refused(given):
    with pytest.raises(incr.InvalidArgument) as raised:
        analyze().to_frame(**given)
    assert raised.value.field == next(iter(given))


# The decision, the notes and the printed table


def test_roles_decide_and_the_table_says_so():
    result = decided()
    assert result.decision == incr.Decision("pass", ())
    assert [row.finding for row in result.rows] == ["better", "no_worse", "better"]
    assert result.sample_ratio.finding == "consistent"
    assert result.sample_ratio.counts == {"a": 1500, "b": 1499}
    lines = repr(result).splitlines()
    assert lines[0].split() == DEFAULT and len(lines[1].split()) == 12
    assert "decision: pass" in lines and "arm sizes: consistent" in lines
    assert "decision" not in repr(analyze())


def test_notes_of_the_data_and_of_a_pair_of_arms_come_with_the_result():
    skewed = {**USERS, "orders": [1000 if i % 1000 < 2 else 1 for i in USERS["user"]]}
    skewed["bought"] = [None if i % 2 and i % 3 else x for i, x in enumerate(USERS["bought"])]
    metrics = [METRICS[1], incr.conversion("bought", missing="skip")]
    result = analyze(pl.DataFrame(skewed)[1:], metrics=metrics)
    codes = {(note.code, note.metric, note.arm) for note in result.notes}
    assert ("missing_differs_by_arm", "bought", None) in codes
    assert ("skewed_denominator", "spend/orders", "b") in codes
    assert sum(line.startswith("note: ") for line in repr(result).splitlines()) == len(codes)


def test_a_notebook_shows_a_table_and_no_markup_of_the_data():
    result = analyze(metrics=[incr.mean("spend", name="<b>spend</b>")])
    page = result._repr_html_()
    assert page.count("<tr>") == 3 and "&lt;b&gt;spend" in page and "<b>" not in page


# Files


@pytest.mark.parametrize("library", LIBRARIES.values(), ids=LIBRARIES)
def test_a_saved_result_is_the_same_result(library, tmp_path):
    result = decided(library)
    result.save(tmp_path / "saved")
    again = incr.load(tmp_path / "saved")
    assert again == result and again.provenance == result.provenance
    assert (again.spec, again.decision) == (result.spec, result.decision)
    assert repr(again) == repr(result) and type(again.to_frame()) is type(result.to_frame())
    assert columns(again.to_frame("full")) == columns(result.to_frame("full"))
    for same in (pickle.loads(pickle.dumps(result)), copy.deepcopy(result)):
        assert same == result


def row_with(**given):
    return lambda saved: saved["body"]["rows"][0].update(given)


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (row_with(colour=1), "colour"),
        (lambda saved: saved["body"]["rows"][0].pop("p_value"), "p_value"),
        (lambda saved: saved["body"].pop("decision"), "decision"),
        (lambda saved: saved.update(body=[]), "the result"),
        (row_with(p_value="0.001"), "p_value"),
        (row_with(n_control=True), "n_control"),
        (row_with(selected=1), "selected"),
        (row_with(date="soon"), "soon"),
        (lambda saved: saved["body"]["sample_ratio"]["counts"].update(a="many"), "counts"),
        (row_with(metric="sales"), "sales"),
        (row_with(arm="z"), "'z'"),
        (row_with(control_arm="z"), "'z'"),
        (row_with(effect_lower=0.9, effect_upper=0.1), "effect"),
        (row_with(diff_lower=9.0), "diff"),
        (lambda saved: saved.update(holds="picture"), "picture"),
    ],
)
def test_a_file_that_contradicts_itself_is_refused(change, says, tmp_path):
    path = tmp_path / "saved"
    decided().save(path)
    saved = json.loads(path.read_text())
    change(saved)
    path.write_text(json.dumps(saved))
    with pytest.raises(incr.InvalidData) as raised:
        incr.load(path)
    assert raised.value.code == "unreadable" and raised.value.route
    assert says in raised.value.reason


def test_a_file_of_another_format_names_the_release_to_use(tmp_path):
    path = tmp_path / "saved"
    decided().save(path)
    path.write_text(json.dumps(json.loads(path.read_text()) | {"format": 99, "release": "7.0"}))
    with pytest.raises(incr.StaleArtifact) as raised:
        incr.load(path)
    assert "7.0" in raised.value.route


# What was declared, and where


def test_a_spec_a_summary_and_the_table_give_the_same_rows():
    table, spec = pl.DataFrame(USERS), incr.Spec(control="a", metrics=METRICS)
    want = analyze()
    assert analyze(table, spec, arm="variant").rows == want.rows
    summary = incr.summarize(table, spec, arm="variant")
    assert incr.analyze(summary, spec).rows == want.rows
    bare = incr.analyze(summary, control="a")
    assert bare.rows == want.rows and bare.spec.metrics == tuple(METRICS)
    with pytest.raises(incr.InvalidArgument) as raised:
        analyze(table, spec, arm="variant", control="b")
    assert (raised.value.code, raised.value.field) == ("conflicting_option", "control")


def test_statistics_of_your_own_are_analyzed():
    stats = pl.DataFrame(
        {
            "metric": ["spend", "spend", "bought", "bought"],
            "arm": ["a", "b"] * 2,
            "n": [400, 500, 4000, 5000],
            "mean": [10.0, 11.0, None, None],
            "sd": [4.0, 5.0, None, None],
            "successes": [None, None, 2000, 2600],
        }
    )
    metrics = [incr.mean("spend"), incr.conversion("bought")]
    result = incr.analyze(incr.Summary.from_stats(stats, metrics=metrics), control="a")
    spend, bought = result.rows
    assert spend.diff == pytest.approx(1.0)
    assert spend.diff_upper - spend.diff == pytest.approx(1.9630 * (0.04 + 0.05) ** 0.5, rel=1e-3)
    assert bought.lift == pytest.approx(0.04) and bought.successes_treatment == 2600
    assert result.sample_ratio.reason == "scheme_not_declared"


LOOKS = {"sequential": incr.Sequential(method="exact"), "design": HALVES}
PRIOR = ModuleType("prior")
PRIOR.kind = "normal"
SCHEDULE = incr.switchback.SwitchbackObservationSchedule(assignments=None, units=("n",), cycles=2)
NOT_YET = [
    ("sequential", LOOKS),
    ("by", {"by": "country"}),
    ("date", {"date": "day", "unit": "user"}),
    ("trend", {"trend": "daily"}),
    ("previous", {"previous": "a result"}),
    ("design", {"design": incr.Encouragement(uptake="clicked")}),
    ("design", {"design": incr.Observational(adjust=["age"])}),
    ("design", {"design": SCHEDULE}),
    ("metrics", {"metrics": [incr.quantile("spend", 0.9)]}),
    ("metrics", {"metrics": [incr.custom("spend", max)]}),
    ("metrics", {"metrics": [incr.retention("active", 7)]}),
    ("days", {"metrics": [incr.mean("spend", days=7)]}),
    ("prior", {"metrics": [incr.mean("spend", prior=PRIOR)]}),
    ("covariate", {"metrics": [incr.mean("spend", covariate="before")]}),
    ("covariate", {"metrics": [incr.mean("spend", covariate=["before", "plan"])]}),
]


@pytest.mark.parametrize(("field", "given"), NOT_YET, ids=[field for field, _ in NOT_YET])
def test_what_this_version_does_not_do_is_refused_before_the_data_is_read(field, given):
    with pytest.raises(incr.Unsupported) as raised:
        analyze(object(), **given)  # which reading would refuse as no table
    assert raised.value.field == field and raised.value.route


def test_a_warehouse_table_is_refused():
    with pytest.raises(incr.Unsupported) as raised:
        analyze(ibis.memtable(pl.DataFrame(USERS)))
    assert (raised.value.code, raised.value.field) == ("unsupported", "data")


def test_a_one_sided_level_of_a_half_or_more_is_refused():
    sided = {"alpha": 0.6, "alternative": "greater"}
    base = incr.Baseline.mean(20.0, 20.0)
    for call in (lambda: analyze(**sided), lambda: incr.sample_size(base, lift=0.1, **sided)):
        with pytest.raises(incr.OutOfRange) as raised:
            call()
        assert (raised.value.code, raised.value.field) == ("out_of_range", "alpha")


def test_a_spec_that_is_none_is_refused():
    with pytest.raises(incr.InvalidArgument) as raised:
        incr.analyze(pl.DataFrame(USERS), METRICS)
    assert raised.value.field == "spec"


@pytest.mark.parametrize("option", [{"role": "primary"}, {"cap": 5.0}, {"missing": "zero"}])
def test_a_switchback_ignores_no_option_of_a_metric(option):
    metric = incr.mean("orders", **option)
    with pytest.raises(incr.IncrError) as raised:
        incr.switchback.declare.specs([metric], None, forecasts=False)
    assert next(iter(option)) in raised.value.field


# Units and names


def test_a_unit_says_what_it_needs_and_gives_the_cells(monkeypatch):
    """A median from the units' own values, beside an ordinary metric."""
    unit = ModuleType("toy_quantile")

    def cells(reading, metric, spec):
        values, arm = reading.values(metric, None)[metric.outcome], reading.units.arm
        middle = {label: float(np.quantile(values[arm == label], metric.q)) for label in "ab"}
        diff = Effect(middle["b"] - middle["a"])
        key = Key(metric.name, "b")
        return [Cell(key, lambda _: Row(key=key, method="toy", scale="diff", diff=diff))]

    unit.needs = lambda metric, spec, schema: Needs(moments=False, values=schema["spend"] != "time")
    unit.cells = cells
    monkeypatch.setitem(sys.modules, "toy_quantile", unit)
    monkeypatch.setitem(_units.UNITS, "quantile", "toy_quantile")
    pair = pl.DataFrame(USERS)[1:]
    result = analyze(pair, metrics=[incr.quantile("spend", 0.5, name="median"), METRICS[0]])
    middle = {arm: pair.filter(variant=arm)["spend"].median() for arm in "ab"}
    assert result.row(metric="median").diff == pytest.approx(middle["b"] - middle["a"])
    assert result.row(metric="spend") == analyze(pair, metrics=METRICS[:1]).rows[0]


PROMISED = "analyze sample_size power mde load mean ratio conversion Spec Randomized Baseline "
PROMISED += "Sequential Metric Result Plan Decision IncrError InvalidArgument InvalidDefinition "
PROMISED += "InvalidData Unsupported OutOfRange StaleArtifact"
EXPERIMENTAL = "summarize Summary quantile retention custom Encouragement Observational"


def test_the_package_has_the_names_of_the_page_and_no_others():
    assert sorted(incr.__all__) == sorted(f"{PROMISED} {EXPERIMENTAL}".split())
    assert all(hasattr(incr, name) for name in incr.__all__)
