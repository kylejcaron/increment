"""The one call and what it gives back: rows, frames, the decision, the printed table, the file."""

import ast
import copy
import json
import math
import pickle
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import increment as incr
from increment.cells import (
    DECISION_REASONS,
    METHODS,
    NOTES,
    REASONS,
    Decision,
    Effect,
    Key,
    Row,
    Verdict,
)
from increment.result import result_row
from increment.tables import as_text

LIBRARIES = {"polars": pl.DataFrame, "pandas": pd.DataFrame, "pyarrow": pa.table}
DEFAULT = ["metric", "arm", "control", "treatment", "effect", "effect_lower", "effect_upper"]
DEFAULT += ["scale", "confidence", "p_value", "finding", "reason"]
FURTHER = ["control_arm", "n_control", "n_treatment"]
FURTHER += ["lift", "lift_lower", "lift_upper", "log_lift_se", "diff", "diff_lower", "diff_upper"]
FURTHER += ["diff_se", "se", "df", "role", "alternative", "method", "selected"]
FURTHER += ["clusters_control", "clusters_treatment", "successes_control", "successes_treatment"]
ARM_ERRORS = ["control_se", "treatment_se"]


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


@cache
def usual():
    return analyze()


@cache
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
    result, same = analyze(library(USERS)), usual()
    assert result.rows == same.rows
    assert isinstance(result.to_frame(), type(library(USERS)))
    assert list(columns(result.to_frame())) == DEFAULT
    assert list(columns(result.to_frame(detail="full"))) == DEFAULT + FURTHER + ARM_ERRORS
    for detail in ("default", "full"):
        for backend in LIBRARIES:
            frame = result.to_frame(detail=detail, backend=backend)
            assert columns(frame) == columns(same.to_frame(detail=detail))
            assert isinstance(frame, type(LIBRARIES[backend](USERS)))


def test_a_frames_types_do_not_depend_on_what_is_missing():
    """The arm of one user has no interval, and no row a cluster."""
    for held in (usual(), analyze(metrics=METRICS[2:])):
        schema = held.to_frame("full").schema
        assert (schema["effect_lower"], schema["selected"]) == (pl.Float64, pl.Boolean)
        assert (schema["reason"], schema["clusters_control"]) == (pl.String, pl.Int64)


def test_rows_are_by_metric_then_arm_and_an_empty_cell_has_its_reason():
    result = usual()
    assert [(row.metric, row.arm) for row in result.rows] == [
        (metric, arm) for metric in ("spend", "spend/orders", "bought") for arm in "bc"
    ]
    for row in result.to_frame().iter_rows(named=True):
        assert row["reason"] or None not in {**row, "reason": ""}.values()
    lone = result.row(metric="spend", arm="c")
    assert (lone.finding, lone.reason) == ("unavailable", "too_few_units")


def _ratio_error(y, d):
    """The delta method's standard error of a mean over a mean, from the units of one arm."""
    return (y - y.sum() / d.sum() * d).std(ddof=1) / (d.mean() * math.sqrt(len(y)))


# Each metric's outcome, its denominator and the arm's error by its closed form.
PLAIN = {
    "spend": ("spend", None, lambda y, d: y.std(ddof=1) / math.sqrt(len(y))),
    "bought": ("bought", None, lambda y, d: math.sqrt(y.mean() * (1 - y.mean()) / (len(y) - 1))),
    "spend/orders": ("spend", "orders", _ratio_error),
}


@pytest.mark.parametrize("metric", PLAIN)
def test_a_row_keeps_each_arms_plain_error(metric):
    outcome, over, error = PLAIN[metric]
    row = usual().row(metric=metric, arm="b")
    for arm, key in (("a", "control_se"), ("b", "treatment_se")):
        units = pl.DataFrame(USERS).filter(pl.col("variant") == arm)
        y = units[outcome].cast(pl.Float64).to_numpy()
        d = np.ones(len(y)) if over is None else units[over].cast(pl.Float64).to_numpy()
        assert row.extra[key] == pytest.approx(error(y, d), rel=1e-9)


def test_a_conversion_tested_exactly_keeps_each_arms_plain_error():
    # Few conversions in each arm, so the exact test decides the row.
    bought = [1] * 3 + [0] * 9 + [1] * 6 + [0] * 6
    small = pl.DataFrame({"variant": ["a"] * 12 + ["b"] * 12, "bought": bought})
    row = analyze(small, metrics=[incr.conversion("bought")]).row(metric="bought", arm="b")
    assert row.method == "exact"
    assert row.extra["control_se"] == pytest.approx(math.sqrt(3 / 12 * 9 / 12 / 11), rel=1e-9)
    assert row.extra["treatment_se"] == pytest.approx(math.sqrt(6 / 12 * 6 / 12 / 11), rel=1e-9)


def with_extras():
    """USERS of arms a and b, with a pre-period covariate and a cluster that never crosses an arm."""
    draw = np.random.default_rng(9)
    kept = pl.DataFrame(USERS).filter(pl.col("variant") != "c")
    land = [f"{arm}{user // 150}" for user, arm in zip(kept["user"], kept["variant"], strict=True)]
    enrolled = [date(2025, 3, 1 + day) for day in draw.integers(0, 10, size=kept.height)]
    return kept.with_columns(
        pre=pl.Series(draw.normal(size=kept.height)),
        land=pl.Series(land),
        enrolled=pl.Series(enrolled),
    )


def _sd_error(y, d):
    """The standard deviation of an arm's units over the square root of their number."""
    return y.std(ddof=1) / math.sqrt(len(y))


@pytest.mark.parametrize(
    ("given", "metric", "over", "error"),
    [
        (
            {"design": incr.Randomized(cluster="land"), "metrics": [incr.mean("spend")]},
            "spend",
            None,
            None,
        ),
        (
            {"metrics": [incr.ratio("spend", "orders", covariate="pre")]},
            "spend/orders",
            "orders",
            _ratio_error,
        ),
        (
            {
                "metrics": [incr.mean("spend", covariate="pre")],
                "design": HALVES,
                "unit": "user",
                "exposed": "enrolled",
                "sequential": incr.Sequential(method="asymptotic", expected_units=20_000),
            },
            "spend",
            None,
            _sd_error,
        ),
    ],
    ids=["clustered", "ratio_with_covariate", "look_with_covariate"],
)
def test_a_clustered_ratio_or_look_row_has_the_arm_errors_its_kind_gives(
    given, metric, over, error
):
    data = with_extras()
    row = analyze(data, **given).row(metric=metric, arm="b")
    if error is None:
        assert "control_se" not in row.extra and "treatment_se" not in row.extra
        return
    for arm, key in (("a", "control_se"), ("b", "treatment_se")):
        units = data.filter(pl.col("variant") == arm)
        y = units["spend"].cast(pl.Float64).to_numpy()
        d = np.ones(len(y)) if over is None else units[over].cast(pl.Float64).to_numpy()
        assert row.extra[key] == pytest.approx(error(y, d), rel=1e-9)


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
    assert (spend.se, result.row(metric="refund").se) == (spend.log_lift_se, result.rows[1].diff_se)


def keyed(**keys):
    """A result with a row of further keys, as segments, days and designs will give."""
    key = Key("spend", "b", **keys)
    lift = Effect(0.1, 0.05, 9.0, 0.0, 0.2, 0.95)
    row = Row(key=key, method="welch", lift=lift, p_value=0.04, finding="higher")
    more = result_row(replace(row, key=key._replace(arm="c"), extra={"posterior": 0.1}), "a")
    return replace(usual(), rows=(result_row(row, "a"), more))


@pytest.mark.parametrize(
    ("keys", "moved"),
    [
        ({"segment": "eu"}, ["treatment"]),
        ({"segment": "eu", "estimand": "itt"}, ["treatment", "p_value"]),
        ({"date": date(2025, 1, 2)}, ["p_value"]),
        ({"segment": "eu", "date": date(2025, 1, 2)}, ["p_value", "confidence"]),
        (
            {"segment": "eu", "date": date(2025, 1, 2), "estimand": "itt"},
            ["p_value", "confidence", "treatment"],
        ),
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
        usual().row(**keys)
    assert (raised.value.code, raised.value.field) == (code, field) and raised.value.route


@pytest.mark.parametrize("given", [{"detail": "all"}, {"backend": "r"}])
def test_a_frame_that_cannot_be_made_is_refused(given):
    with pytest.raises(incr.InvalidArgument) as raised:
        usual().to_frame(**given)
    assert raised.value.field == next(iter(given))


# The decision, the notes and the printed table


def test_roles_decide_and_the_table_says_so():
    result = decided()
    assert result.decision.verdict == "pass" and not result.decision.reasons
    assert [row.finding for row in result.rows] == ["better", "no_worse", "better"]
    assert result.sample_ratio.finding == "consistent"
    assert result.sample_ratio.counts == {"a": 1500, "b": 1499}
    lines = repr(result).splitlines()
    assert (
        lines[0].split() == [*DEFAULT[:-1]] and len(lines[1].split()) == 11
    )  # no reason: no column
    assert (
        "decision: pass" in lines
        and "arm sizes: consistent with each unit drawn on its own at these shares" in lines
    )


def test_a_result_without_roles_says_that_nothing_is_decided():
    """Only of the whole experiment: by segment, a role would give no verdict."""
    lines = [line for line in repr(usual()).splitlines() if line.startswith("decision")]
    assert len(lines) == 1 and lines[0].startswith("decision: not_evaluated")
    assert "role=" in lines[0]
    assert lines[0] in usual()._repr_html_().replace("&quot;", '"').replace("&#x27;", "'")
    table = pl.DataFrame(USERS).with_columns(country=pl.lit("us"))
    split = analyze(table, by="country")
    assert not [line for line in repr(split).splitlines() if line.startswith("decision")]
    own = analyze(metrics=[incr.custom("spend", lambda treatment, control: {"estimate": 1.0})])
    assert "decision" not in repr(own)  # which takes no role


def test_what_every_row_shares_is_said_once_and_not_in_columns():
    """The frame keeps every column; a row of another scale or level brings the column back."""
    alike = analyze(metrics=METRICS[:1], data=pl.DataFrame(USERS).filter(pl.col("variant") != "c"))
    lifts, level = "effects are lifts, relative to control", "95% intervals"
    kept = [name for name in DEFAULT if name not in ("scale", "confidence", "reason")]
    lines = repr(alike).splitlines()
    assert lines[0].split() == kept and lines[2] == f"{lifts}; {level}"
    assert f"<p>{lines[2]}</p>" in alike._repr_html_() and "confidence" not in alike._repr_html_()
    assert columns(alike.to_frame()).keys() == set(DEFAULT)
    levels = replace(alike, rows=(alike.rows[0], replace(alike.rows[0], confidence=0.9)))
    assert repr(levels).splitlines()[0].split() == [*kept[:7], "confidence", *kept[7:]]
    assert lifts in repr(levels).splitlines() and level not in repr(levels)
    # A level so strict that it would round to 100% is written out.
    strict = replace(alike, rows=(replace(alike.rows[0], confidence=1.0 - 1e-7),))
    assert "99.99999% intervals" in repr(strict)


def test_the_table_says_which_arm_passes_and_which_margin_was_broken(tmp_path):
    """Three arms of 1,000: b converts more, c does not, and refunds more than allowed."""
    rates = {"a": (200, 30), "b": (300, 30), "c": (200, 90)}
    table = pl.DataFrame(
        [
            {"arm": arm, "bought": i < bought, "refund": i < refunds}
            for arm, (bought, refunds) in rates.items()
            for i in range(1000)
        ],
        orient="row",
    )
    result = incr.analyze(
        table,
        arm="arm",
        control="a",
        metrics=[
            incr.conversion("bought", role="primary", better="higher"),
            incr.conversion("refund", role="guardrail", better="lower", margin_diff=0.03),
        ],
        design=incr.Randomized(allocation=dict.fromkeys(rates, 1)),
    )
    why = "block (guardrail_worse: refund with margin_diff=0.03; primary_inconclusive: bought)"
    lines = repr(result).splitlines()
    said = [f"decision: {why}", "decision for b: pass", f"decision for c: {why}"]
    assert [line for line in lines if line.startswith("decision")] == said
    assert result.decision.arms["b"].verdict == "pass"
    printed = str(result.decision).splitlines()
    assert printed[0].startswith("block (") and repr(result.decision).startswith("Decision(")
    for code in result.decision.reasons:
        assert f"{code}: {DECISION_REASONS[code]}" in printed
    assert "for b: pass" in printed and f"for c: {printed[0]}" in printed
    arms = {"b": Verdict("block", ("guardrail_inconclusive",)), "c": Verdict("pass")}
    apart = str(Decision("not_evaluated", ("guardrail_unavailable",), {}, arms)).splitlines()
    for code in ("guardrail_unavailable", "guardrail_inconclusive"):  # an arm's own reason too
        assert f"{code}: {DECISION_REASONS[code]}" in apart
    own = str(Decision("not_evaluated", ("delivered_other_arm",))).splitlines()  # a unit's word
    assert any(line.startswith("delivered_other_arm: ") for line in own)
    result.save(tmp_path / "three")
    assert incr.load(tmp_path / "three").decision == result.decision


def test_the_table_says_once_what_each_reason_means():
    """Those of the rows, and those of the decision where a role asks for one."""
    lone = f"too_few_units: {REASONS['too_few_units']}"
    plain = usual()  # c holds one user, in every metric
    for shown in (repr(plain).splitlines(), plain._repr_html_().split("<p>")):
        assert sum(line.startswith(lone) for line in shown) == 1
    assert "incomplete_scope" not in repr(plain) and "primary_unavailable" not in repr(plain)
    judged = analyze(metrics=ROLES[:1])
    lines = repr(judged).splitlines()
    assert "decision: not_evaluated (allocation_not_declared; primary_unavailable: spend)" in lines
    for code in (*judged.decision.reasons, "too_few_units"):
        assert sum(line.startswith(f"{code}: ") for line in lines) == 1


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (0.05608, "0.0561"),
        (-0.00012345, "-0.000123"),
        (9999.1234, "9999.1234"),
        (-12345.678, "-12345.7"),
        (4999434.3651, "4999434"),
        (5123456789.0, "5123456789"),
        (2.5e17, "2.5e+17"),
        (0.0, "0.0000"),
        (None, "null"),
    ],
)
def test_a_number_is_printed_with_the_digits_a_reader_can_use(value, shown):
    row = replace(usual().rows[0], effect=value)
    assert as_text([row], ["effect"]) == [["effect"], [shown]]


def test_a_reason_of_your_own_statistic_is_left_to_your_own_words():
    def median(treatment, control):
        return {"reason": "ask Ann"}

    result = analyze(metrics=[incr.custom("spend", median)])
    assert {row.reason for row in result.rows} == {"ask Ann"} and "ask Ann: " not in repr(result)


def test_notes_of_the_data_and_of_a_pair_of_arms_come_with_the_result():
    skewed = {**USERS, "orders": [1000 if i % 1000 < 2 else 1 for i in USERS["user"]]}
    skewed["bought"] = [None if i % 2 and i % 3 else x for i, x in enumerate(USERS["bought"])]
    metrics = [METRICS[1], incr.conversion("bought", missing="skip")]
    result = analyze(pl.DataFrame(skewed)[1:], metrics=metrics)
    codes = {(note.code, note.metric, note.arm) for note in result.notes}
    assert ("missing_differs_by_arm", "bought", None) in codes
    assert ("skewed_denominator", "spend/orders", "b") in codes
    assert sum(line.startswith("note: ") for line in repr(result).splitlines()) == len(codes)


@pytest.mark.parametrize(
    ("given", "way"),
    [({"confidence": 0.9}, "alpha="), ({"metric": 1}, "metrics="), ({"x": 1}, "x=")],
)
def test_an_unknown_keyword_is_refused_with_the_one_that_was_meant(given, way):
    with pytest.raises(incr.InvalidArgument) as raised:
        analyze(**given)
    assert (raised.value.code, raised.value.field) == ("invalid_option", next(iter(given)))
    assert way in raised.value.route and "alpha" in raised.value.allowed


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
    assert [row.extra for row in again.rows] == [row.extra for row in result.rows]
    said = json.loads((tmp_path / "saved").read_text())["release"]
    assert said == result.provenance["release"] == incr.__version__
    assert (again.spec, again.decision) == (result.spec, result.decision)
    lines, plan = repr(again).splitlines(), "plan: the file does not show when it was made"
    assert plan in again._repr_html_() and plan not in repr(result)
    assert "\n".join(line for line in lines if line != plan) == repr(result)
    assert type(again.to_frame()) is type(result.to_frame())
    assert columns(again.to_frame("full")) == columns(result.to_frame("full"))
    for same in (pickle.loads(pickle.dumps(result)), copy.deepcopy(result)):
        assert same == result


def test_a_file_saved_before_the_arm_errors_still_loads(tmp_path):
    result = usual()
    result.save(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved").read_text())
    for row in saved["body"]["rows"]:
        row["extra"].pop("control_se", None)
        row["extra"].pop("treatment_se", None)
    (tmp_path / "older").write_text(json.dumps(saved))
    older = incr.load(tmp_path / "older")
    assert [row.control for row in older.rows] == [row.control for row in result.rows]
    assert all("control_se" not in row.extra for row in older.rows)


def test_a_loaded_result_says_when_its_plan_was_saved_by_what_the_files_say(tmp_path):
    def shown(result):
        result.save(tmp_path / "result")
        again = incr.load(tmp_path / "result")
        (line,) = (line for line in repr(again).splitlines() if line.startswith("plan: "))
        assert "plan: " not in repr(result)
        return again, line

    began = datetime.now(UTC).replace(microsecond=0)
    path, spec = tmp_path / "plan", analyze(metrics=METRICS[:1]).spec
    spec.save(path)
    file = json.loads(path.read_text())
    assert began <= datetime.fromisoformat(file["saved"]) <= datetime.now(UTC)
    path.write_text(json.dumps(file | {"saved": "2025-03-01T02:12:00+03:00"}))
    plan = incr.load(path)
    assert plan == spec
    table = pl.DataFrame(USERS)
    again, line = shown(incr.analyze(table, plan))
    assert "2025-02-28 23:12 UTC" in line and "no proof" in line
    assert again.provenance["plan_saved"] == "2025-03-01T02:12:00+03:00"
    assert "2025-02-28 23:12 UTC" in shown(incr.analyze(table, again.spec))[1]
    # A plan that was changed or added to after the file is not the plan in the file.
    for other in (spec, plan.replace(alpha=0.01), plan.adding(fdr=0.2)):
        assert "does not show" in shown(incr.analyze(table, other))[1]
    path.write_text(json.dumps({name: file[name] for name in file if name != "saved"}))
    assert "does not show" in shown(incr.analyze(table, incr.load(path)))[1]
    path.write_text(json.dumps(file | {"saved": "long ago"}))
    with pytest.raises(incr.InvalidData) as raised:
        incr.load(path)
    assert raised.value.code == "unreadable"


def row_with(**given):
    return lambda saved: saved["body"]["rows"][0].update(given)


def decided_as(**given):
    return lambda saved: saved["body"]["decision"].update(given)


def noted(**given):
    """A note of a real result with something else in it."""
    note = {"code": "few_clusters", "message": "", "metric": None, "arm": None, "segment": None}
    note |= {"date": None, "details": {}} | given
    return lambda saved: saved["body"]["notes"].append(note)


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
        (lambda saved: saved["body"]["sample_ratio"]["expected"].update(a=None), "expected"),
        (row_with(metric="sales"), "sales"),
        (row_with(arm="z"), "'z'"),
        (row_with(control_arm="z"), "'z'"),
        (row_with(effect_lower=0.9, effect_upper=0.1), "effect"),
        (row_with(diff_lower=9.0), "diff"),
        (lambda saved: saved.update(holds="picture"), "picture"),
        (row_with(finding="banana"), "banana"),
        (row_with(finding=None), "finding"),
        (row_with(scale="percent"), "percent"),
        (row_with(method="magic"), "magic"),
        (row_with(reason="bad luck"), "bad luck"),
        (row_with(role="secondary"), "secondary"),
        (row_with(alternative="more"), "more"),
        (row_with(p_value=7.0), "p_value"),
        (row_with(confidence=2), "confidence"),
        (row_with(effect=math.nan), "effect"),
        (row_with(extra={"posterior": math.inf}), "posterior"),
        (decided_as(verdict="ship it"), "ship it"),
        (decided_as(reasons=["bad luck"]), "bad luck"),
        (decided_as(reasons=["primary_inconclusive"]), "pass"),
        (decided_as(verdict="block"), "block"),
        (lambda saved: saved["body"]["sample_ratio"].update(finding="fine"), "fine"),
        (lambda saved: saved["body"]["sample_ratio"].update(reason="shy"), "shy"),
        (noted(code="hm"), "hm"),
        (noted(metric="sales"), "sales"),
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


def test_a_folder_is_not_loaded_and_the_store_that_reads_it_is_named(tmp_path):
    incr.Store(tmp_path).save(decided(), "checkout")
    with pytest.raises(incr.InvalidData) as raised:
        incr.load(tmp_path)
    assert (raised.value.code, raised.value.field) == ("unreadable", "path")
    assert f"incr.Store({str(tmp_path)!r})" in raised.value.route


def test_a_result_opens_without_the_libraries_that_made_it(tmp_path):
    decided().save(tmp_path / "saved")
    code = (
        "import sys, increment as incr; incr.load('saved').row(metric='spend'); print(*sys.modules)"
    )
    ran = [sys.executable, "-c", code]
    env = {"PYTHONPATH": str(Path(incr.__file__).parents[1])}
    loaded = subprocess.run(ran, cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    assert not {"numpy", "scipy"} & {name.split(".")[0] for name in loaded.stdout.split()}


def test_every_word_a_result_can_hold_is_known_to_the_file():
    """A new method or note has its line in `cells.py`, or a saved result would not open again."""
    notes, methods = set(), set()
    for path in Path(incr.__file__).parent.rglob("*.py"):
        for call in ast.walk(ast.parse(path.read_text())):
            if isinstance(call, ast.Call):
                name = getattr(call.func, "id", getattr(call.func, "attr", None))
                given = {one.arg: one.value for one in call.keywords}
                if name in ("Note", "note", "note_on"):
                    said = [one for one in call.args[:2] if isinstance(one, ast.Constant)]
                    notes.update(one.value for one in said[:1])
                elif name in ("Row", "replace") and "method" in given:
                    said = ast.walk(given["method"])
                    methods.update(one.value for one in said if isinstance(one, ast.Constant))
    assert {"few_clusters", "window_not_over"} <= notes and {"welch", "exact"} <= methods
    assert notes <= NOTES.keys() | REASONS.keys()
    assert methods - {""} <= METHODS.keys()


# What was declared, and where


def test_a_spec_a_summary_and_the_table_give_the_same_rows():
    table, spec = pl.DataFrame(USERS), incr.Spec(control="a", metrics=METRICS)
    want = usual()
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
            "n": [400, 500, 200, 250],
            "mean": [10.0, 11.0, None, None],
            "sd": [4.0, 5.0, None, None],
            "successes": [None, None, 20, 30],
        }
    )
    metrics = [incr.mean("spend"), incr.conversion("bought")]
    result = incr.analyze(incr.Summary.from_stats(stats, metrics=metrics), control="a")
    spend, bought = result.rows
    assert spend.diff == pytest.approx(1.0)
    assert spend.diff_upper - spend.diff == pytest.approx(1.9630 * (0.04 + 0.05) ** 0.5, rel=1e-3)
    assert bought.lift == pytest.approx(0.2) and bought.successes_treatment == 30
    assert result.sample_ratio.reason == "allocation_not_declared"


@pytest.mark.parametrize(
    ("field", "given"),
    [
        ("design", {"design": incr.bayes.Normal(0.0, 0.1)}),
        ("prior", {"metrics": [incr.mean("spend", prior=HALVES)]}),
    ],
)
def test_a_value_in_the_wrong_place_is_refused_before_the_data_is_read(field, given):
    given = {"arm": "variant", "control": "a", "metrics": METRICS} | given
    for call in (incr.analyze, incr.summarize):
        with pytest.raises(incr.InvalidArgument) as raised:
            call(object(), **given)  # which reading would refuse as no table
        assert raised.value.field == field and raised.value.route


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


# Names


PROMISED = "analyze sample_size power mde load mean ratio conversion Spec Randomized Baseline "
PROMISED += "Sequential Exposures Metric Result Plan Decision IncrementError InvalidArgument InvalidDefinition "
PROMISED += "InvalidData Unsupported OutOfRange StaleArtifact Store"
EXPERIMENTAL = (
    "summarize Summary quantile retention custom long_term Encouragement Observational explain"
)


def test_the_package_has_the_names_of_the_page_and_no_others():
    pytest.importorskip("ibis")  # `Exposures` and `measure` need it
    assert sorted(incr.__all__) == sorted(f"{PROMISED} {EXPERIMENTAL}".split())
    assert all(hasattr(incr, name) for name in incr.__all__)
