"""`incr.program.record`: a programme's track record over saved experiment results."""

import json
import math
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment import measure
from increment.errors import IncrementError, refuse
from increment.program import effects

from .program_support import MISMATCH, arms_row, result
from .warehouse_support import connect

DIFFS = [0.9, -0.3, 1.6, 0.2, 0.0, 2.4]
ERRORS = [0.5, 0.4, 0.8, 0.3, 0.6, 1.0]
Z = stats.norm.isf(0.025)


def saved_row(**fields):
    """A row as a store takes it: with what every saved row has."""
    return arms_row(
        **{
            "scale": "lift",
            "method": "welch",
            "control_arm": "a",
            "finding": "inconclusive",
            **fields,
        }
    )


def stored(tmp_path, results):
    store = incr.Store(tmp_path)
    for name, one in results.items():
        store.save(one, name)
    return store


def table(names):
    return pl.DataFrame({"experiment": list(names)})


def recorded(tmp_path, results, names=None, **options):
    store = stored(tmp_path, results)
    return incr.program.record(store, table(names or results), "y", **options)


def differences(diffs=DIFFS, errors=ERRORS, **fields):
    """One experiment per difference; without arm errors the row's own error and df are read."""
    return {
        f"e{k}": result([saved_row(arm_errors=False, diff=d, diff_se=s, **fields)])
        for k, (d, s) in enumerate(zip(diffs, errors, strict=True), 1)
    }


def lifted(logs, rel_control, rel_treatment):
    """One experiment per log ratio, with a control average of 10 and arm errors relative to it."""
    out = {}
    for k, (y, rc, rt) in enumerate(zip(logs, rel_control, rel_treatment, strict=True), 1):
        treatment = 10.0 * math.exp(y)
        errors = {"control_se": 10.0 * rc, "treatment_se": treatment * rt}
        out[f"e{k}"] = result(
            [
                saved_row(
                    treatment=treatment,
                    diff=treatment - 10.0,
                    diff_se=math.hypot(*errors.values()),
                    lift=math.expm1(y),
                    log_lift_se=math.hypot(rc, rt),
                    extra=errors,
                )
            ]
        )
    return out


def lift_by_hand(logs, rel_control, rel_treatment):
    """The mean corrected log ratio, its error and the leftover lean, from the spec's formulas."""
    q_c, q_t = np.array(rel_control) ** 2, np.array(rel_treatment) ** 2
    y = np.array(logs) - (q_c - q_t) / 2
    v = q_c + q_t

    def cov(a, b):
        return float(np.cov(a, b)[0, 1])

    added = max(0.0, 2 * cov(y, q_t - q_c) + 1.5 * np.mean(q_c**2 + q_t**2))
    error = math.sqrt((v.mean() + added) / len(y))
    lean = abs(-2 / 3 * cov(y, v) + 7 / 12 * np.mean(q_c**2 - q_t**2)) / error
    return float(y.mean()), error, lean


def lines(found):
    return {line.scale: line for line in found.lines}


def noted(found):
    return {note.code: note.details["experiments"] for note in found.notes}


def averaged(line):
    return (line.average, line.average_lower, line.average_upper)


def test_a_record_averages_its_experiments_as_differences(tmp_path):
    found = recorded(tmp_path, differences())
    assert [line.scale for line in found.lines] == ["lift", "diff"]
    line = lines(found)["diff"]
    # The error is metafor 4.8.0's: rma(yi, sei^2, method = "EE", weighted = FALSE), 2026-12-30.
    half = Z * 0.263523138347365
    assert averaged(line) == pytest.approx((0.8, 0.8 - half, 0.8 + half), rel=1e-12)
    assert (line.experiments, line.included, line.reason) == (6, 6, None)
    assert line.measured is None
    assert found.metric == "y"
    assert found.shipped.reason == "no_launches"


def test_a_record_averages_its_experiments_by_their_degrees_of_freedom(tmp_path):
    line = lines(recorded(tmp_path, differences(df=10.0)))["diff"]
    v = np.array(ERRORS) ** 2
    df = v.sum() ** 2 / (v**2 / 10).sum()
    half = stats.t.isf(0.025, df) * math.sqrt(v.sum()) / 6
    assert averaged(line) == pytest.approx((0.8, 0.8 - half, 0.8 + half), rel=1e-12)


def test_a_record_averages_its_experiments_as_corrected_lifts(tmp_path):
    logs = [0.09, -0.03, 0.16, 0.02, 0.0, 0.24]
    control = [0.05, 0.04, 0.08, 0.03, 0.06, 0.10]
    treatment = [0.06, 0.03, 0.07, 0.05, 0.05, 0.12]
    found = recorded(tmp_path, lifted(logs, control, treatment))
    mean, error, _ = lift_by_hand(logs, control, treatment)
    expected = (math.expm1(mean), math.expm1(mean - Z * error), math.expm1(mean + Z * error))
    assert averaged(lines(found)["lift"]) == pytest.approx(expected, rel=1e-9)
    # The rows of an experiment are what was used, before the correction.
    first = found.experiments[0]
    assert (first.lift, first.log_lift_se) == pytest.approx(
        (math.expm1(0.09), math.hypot(0.05, 0.06)), rel=1e-12
    )
    assert first.corrected is None


def test_a_record_forecasts_the_next_experiment_as_a_dense_grid_does(tmp_path):
    fixture = Path(__file__).parent / "program_effects.json"
    case = json.loads(fixture.read_text())["cases"]["ten"]
    line = lines(recorded(tmp_path, differences(case["y"], case["se"])))["diff"]
    expected = case["next_effect"]
    width = expected["upper"] - expected["lower"]
    assert line.chance_above_zero == pytest.approx(expected["probability_increase"], abs=3e-4)
    assert (line.next_lower, line.next_upper) == pytest.approx(
        (expected["lower"], expected["upper"]), abs=1e-3 * width
    )


QUIET = [0.1, -0.2, 0.3, 0.0, -0.1, 0.2, -0.3, 0.1]
STOPPED = [2.0, 2.5, 3.0]  # the differences of the experiments with looks


def with_looks(quiet):
    """`quiet` experiments without looks, and three with looks and far larger estimates."""
    out = differences(QUIET[:quiet], [0.5] * quiet)
    for k, d in enumerate(STOPPED, quiet + 1):
        stopped = saved_row(treatment=10.0 + d, diff=d, lift=d / 10)
        out[f"e{k}"] = result([stopped], sequential=incr.Sequential(method="asymptotic"))
    return out


@pytest.mark.parametrize(("quiet", "corrected"), [(8, True), (7, True), (6, False)])
def test_monitored_experiments_are_corrected_from_ten_on(tmp_path, quiet, corrected):
    found = recorded(tmp_path, with_looks(quiet))
    line = lines(found)["diff"]
    plain = (sum(QUIET[:quiet]) + sum(STOPPED)) / (quiet + 3)
    stopped = [f"e{k}" for k in range(quiet + 1, quiet + 4)]
    if corrected:
        assert line.measured == pytest.approx(plain, rel=1e-12)
        assert sum(QUIET[:quiet]) / quiet < line.average < line.measured
        assert line.average_lower < line.average < line.average_upper
        assert lines(found)["lift"].measured is not None
        assert noted(found)["monitored_corrected"] == stopped
        assert "monitored" not in noted(found)
    else:
        assert line.measured is None
        assert line.average == pytest.approx(plain, rel=1e-12)
        assert noted(found)["monitored"] == stopped
        assert "monitored_corrected" not in noted(found)


def test_a_note_on_looks_says_which_scale_it_is_of(tmp_path):
    results = with_looks(8)
    for name in ("e1", "e2"):  # a control average of zero has no lift: nine lifts, eleven diffs
        no_lift = saved_row(
            control=0.0, lift=None, log_lift_se=None, reason="nonpositive_mean", extra={}
        )
        results[name] = result([no_lift])
    found = recorded(tmp_path, results)
    scales = {note.code: note.details.get("scales") for note in found.notes}
    assert (scales["monitored_corrected"], scales["monitored"]) == (["diff"], ["lift"])
    assert scales["few_experiments"] == ["lift"]


def test_a_model_that_cannot_integrate_costs_only_its_own_fields(tmp_path, monkeypatch):
    def unresolved(y, se):
        raise ArithmeticError("Cannot resolve requested quantile in effect units")

    monkeypatch.setattr("increment.program.effects.fit", unresolved)
    found = recorded(tmp_path, with_looks(8))
    line = lines(found)["diff"]
    plain = (sum(QUIET) + sum(STOPPED)) / 11
    assert line.average == pytest.approx(plain, rel=1e-12)
    assert line.average_lower < plain < line.average_upper
    assert line.reason == "model_not_integrated"
    assert (line.chance_above_zero, line.next_lower, line.next_upper) == (None, None, None)
    assert line.measured is None
    assert "monitored_corrected" not in noted(found)
    assert noted(found)["monitored"] == ["e9", "e10", "e11"]


def test_a_model_too_long_to_lay_out_costs_only_its_own_fields(tmp_path):
    results = differences([-1, -1], [0.48, 0.0003])
    line = lines(recorded(tmp_path, results))["diff"]
    assert line.reason == "model_not_integrated"
    assert line.average == pytest.approx(-1, rel=1e-12)
    assert line.average_lower < -1 < line.average_upper


def test_a_record_averages_mixed_lifts_with_their_degrees_of_freedom(tmp_path):
    logs = [0.09, -0.03, 0.16, 0.02, 0.05, 0.12]
    errors = [0.07, 0.05, 0.06, 0.06, 0.09, 0.04]
    df = [10.0, 30.0, 50.0, None, 8.0, 20.0]
    rel = {"e1": (0.05, 0.06), "e2": (0.04, 0.03), "e3": (0.08, 0.07), "e4": (0.03, 0.05)}
    covariate = [incr.mean("y", covariate="x")]  # e3: its error is below what its arms give
    results = {}
    for k, (y, error, d) in enumerate(zip(logs, errors, df, strict=True), 1):
        name = f"e{k}"
        arms = {}
        if name in rel:
            arms = {
                "control_se": 10.0 * rel[name][0],
                "treatment_se": 10.0 * math.exp(y) * rel[name][1],
            }
        one = saved_row(
            treatment=10.0 * math.exp(y), lift=math.expm1(y), log_lift_se=error, df=d, extra=arms
        )
        results[name] = result([one], covariate if name == "e3" else None)
    found = recorded(tmp_path, results)

    q_c, q_t = (np.array([pair[i] for pair in rel.values()]) ** 2 for i in (0, 1))
    used = np.array(logs)
    used[:4] -= (q_c - q_t) / 2
    v = np.array(errors) ** 2
    added = 2 * np.cov(used[:4], q_t - q_c)[0, 1] + 1.5 * np.mean(q_c**2 + q_t**2)
    error = math.sqrt((v.mean() + max(0.0, added)) / 6)
    spread = sum(one**2 / d for one, d in zip(v, df, strict=True) if d)
    half = stats.t.isf(0.025, v.sum() ** 2 / spread) * error
    expected = tuple(math.expm1(used.mean() + side) for side in (0.0, -half, half))
    assert averaged(lines(found)["lift"]) == pytest.approx(expected, rel=1e-9)
    assert noted(found)["lifts_uncorrected"] == ["e5", "e6"]


def fixture_case(name):
    path = Path(__file__).parent / "program_effects.json"
    return json.loads(path.read_text())["cases"][name]


def looked(controls, treatments, ses):
    """One experiment with looks per pair of arm averages, each arm with the error given."""
    out = {}
    for k, (c, t, se) in enumerate(zip(controls, treatments, ses, strict=True), 1):
        arms = {"control_se": se[0], "treatment_se": se[1]}
        one = saved_row(control=c, treatment=t, diff=t - c, lift=t / c - 1, extra=arms)
        out[f"e{k}"] = result([one], sequential=incr.Sequential(method="asymptotic"))
    return out


def test_a_corrected_difference_is_the_models(tmp_path):
    case = fixture_case("ten")
    arm = [se / math.sqrt(2) for se in case["se"]]
    results = looked([10.0] * 10, [10.0 + y for y in case["y"]], list(zip(arm, arm, strict=True)))
    line = lines(recorded(tmp_path, results))["diff"]
    expected = case["average_effect"]
    width = expected["upper"] - expected["lower"]
    assert line.average == pytest.approx(expected["estimate"], abs=1e-3 * width)
    # The ends are a Normal range around it, which the fixture does not hold.
    _, _, lower, upper = effects.fit(case["y"], case["se"]).average_with_monitored([True] * 10)
    assert (line.average_lower, line.average_upper) == pytest.approx(
        (lower, upper), abs=1e-3 * width
    )
    assert line.measured == pytest.approx(sum(case["y"]) / 10, rel=1e-9)


def test_a_corrected_lift_is_given_as_a_lift(tmp_path):
    case = fixture_case("ten")
    corrected = [y / 10 for y in case["y"]]  # a tenth, as the model scales: errors a lift can have
    # (control, treatment) relative variances summing to 0.01; the excess is positive, so it widens
    q = [(0.009, 0.001), (0.001, 0.009)] * 5
    lean = [(q_c - q_t) / 2 for q_c, q_t in q]
    treatments = [10.0 * math.exp(y + d) for y, d in zip(corrected, lean, strict=True)]
    ses = [
        (10.0 * math.sqrt(q_c), t * math.sqrt(q_t))
        for t, (q_c, q_t) in zip(treatments, q, strict=True)
    ]
    line = lines(recorded(tmp_path, looked([10.0] * 10, treatments, ses)))["lift"]
    assert line.measured == pytest.approx(math.expm1(np.mean(corrected)), rel=1e-9)
    q_c, q_t = (np.array(one) for one in zip(*q, strict=True))
    added = max(0.0, 2 * np.cov(corrected, q_t - q_c)[0, 1] + 1.5 * np.mean(q_c**2 + q_t**2))
    model, model_se, _, _ = effects.fit(
        corrected, [math.sqrt(a + b) for a, b in q]
    ).average_with_monitored([True] * 10)
    se = math.sqrt(model_se**2 + added / 10)
    centre = case["average_effect"]
    width = (centre["upper"] - centre["lower"]) / 10
    assert model == pytest.approx(centre["estimate"] / 10, abs=1e-3 * width)
    z = 1.959964
    assert (line.average, line.average_lower, line.average_upper) == pytest.approx(
        (math.expm1(model), math.expm1(model - z * se), math.expm1(model + z * se)), rel=1e-6
    )
    expected = case["next_effect"]
    width = (expected["upper"] - expected["lower"]) / 10
    assert line.chance_above_zero == pytest.approx(expected["probability_increase"], abs=3e-4)
    assert (math.log1p(line.next_lower), math.log1p(line.next_upper)) == pytest.approx(
        (expected["lower"] / 10, expected["upper"] / 10), abs=1e-3 * width
    )


def test_a_lift_too_noisy_to_read_costs_nothing_else(tmp_path):
    logs = [0.02, -0.01, 0.03, 0.0, 0.01]
    rel = [0.03, 0.04, 0.05, 0.03, 0.04]
    five = lifted(logs, rel, rel)
    noisy = looked([0.001], [10.0], [(0.018, 0.3)])["e1"]
    found = recorded(tmp_path / "six", five | {"e6": noisy})
    alone = recorded(tmp_path / "five", five)
    assert lines(found)["lift"].included == 5
    assert averaged(lines(found)["lift"]) == pytest.approx(averaged(lines(alone)["lift"]))
    assert lines(found)["diff"].included == 6
    assert [one.experiment for one in found.experiments] == [*five, "e6"]
    assert noted(found)["no_lift"] == ["e6"]


class Unreadable:
    """A store whose one run cannot be read."""

    def runs(self, name):
        return [name]

    def load(self, name, *, before=None):
        refuse("unreadable", field="path", value=name, route="the file incr saved")


def test_a_lift_too_noisy_for_its_own_arms_costs_only_its_lift(tmp_path):
    logs = [0.02, -0.01, 0.03, 0.0, 0.01]
    rel = [0.03, 0.04, 0.05, 0.03, 0.04]
    five = lifted(logs, rel, rel)
    lean = result(
        [
            saved_row(
                control=0.005,
                extra={"control_se": 0.2, "treatment_se": 0.4},
                log_lift_se=0.3,
            )
        ],
        [incr.mean("y", covariate="x")],
    )
    found = recorded(tmp_path / "six", five | {"e6": lean})
    alone = recorded(tmp_path / "five", five)
    y, _, _ = lift_by_hand(logs, rel, rel)
    assert lines(found)["lift"].included == 5
    assert lines(found)["lift"].average == pytest.approx(math.expm1(y))
    assert averaged(lines(found)["lift"]) == pytest.approx(averaged(lines(alone)["lift"]))
    assert lines(found)["diff"].included == 6
    assert noted(found)["no_lift"] == ["e6"]


def test_a_store_that_cannot_be_read_stops_the_call():
    with pytest.raises(incr.IncrementError) as refused:
        incr.program.record(Unreadable(), table(["e1"]), "y")
    assert refused.value.code == "unreadable"


def test_a_folder_in_place_of_a_store_is_refused(tmp_path):
    with pytest.raises(incr.IncrementError) as refused:
        incr.program.record(str(tmp_path), table(["e1"]), "y")
    assert (refused.value.code, refused.value.field) == ("invalid_option", "store")


@pytest.mark.parametrize(
    ("chance", "kept", "shown"),
    [(0.29, 0.29, "29%"), (0.979, 0.979, "98%"), (-1e-12, 0.0, " 1%")],
)
def test_a_chance_is_printed_as_the_nearest_percent(tmp_path, monkeypatch, chance, kept, shown):
    # The model's inversion can end a rounding error outside [0, 1].
    monkeypatch.setattr(
        effects.ProgramEffects, "next_effect", lambda self: effects.NextEffect(chance, -1.0, 1.0)
    )
    found = recorded(tmp_path, differences())
    assert lines(found)["diff"].chance_above_zero == kept
    assert shown in str(found)


def test_a_result_with_several_arms_and_no_arm_names_one_with_arm(tmp_path):
    two_arms = {"e6": result([saved_row(arm="b"), saved_row(arm="c")])}
    columns = {"experiment": ["e6"], "launched": [True], "units": [1000.0]}
    found = tracked(tmp_path, two_arms, columns)
    assert noted(found)["launched_left_out"] == ["e6"]
    assert "arm=" in str(found)


def test_an_arm_no_result_has_is_refused_but_one_some_have_is_read(tmp_path):
    results = {"e1": result([saved_row(arm="b")]), "e2": result([saved_row(arm="c")])}
    store = stored(tmp_path, results)
    with pytest.raises(IncrementError) as refused:
        incr.program.record(store, table(results), "y", arm="bb")
    assert (refused.value.code, refused.value.field, refused.value.value) == (
        "invalid_option",
        "arm",
        "bb",
    )
    assert refused.value.allowed == ("b", "c")
    assert refused.value.route == "arm=<one of 'b', 'c'>"
    found = incr.program.record(store, table(results), "y", arm="b")
    assert [line.reason for line in found.experiments] == [None, "no_row"]


def unusable(kind):
    if kind == "allocation_mismatch":
        return {"e6": result([saved_row()], sample_ratio=MISMATCH)}
    if kind == "no_row":
        return {"e6": result([saved_row(metric="z")], [incr.mean("z")])}
    return {}


@pytest.mark.parametrize("reason", ["no_run", "allocation_mismatch", "no_row"])
def test_an_experiment_that_cannot_be_used_is_named_and_costs_nothing(tmp_path, reason):
    five = differences(DIFFS[:5], ERRORS[:5])
    names = [*five, "e6"]
    found = recorded(tmp_path, five | unusable(reason), names)
    line = lines(found)["diff"]
    assert (line.experiments, line.included) == (6, 5)
    assert line.average == pytest.approx(sum(DIFFS[:5]) / 5, rel=1e-12)
    assert [one.experiment for one in found.experiments] == names
    assert [one.reason for one in found.experiments] == [None] * 5 + [reason]
    assert found.experiments[-1].diff is None


def test_wins_are_the_rows_found_better(tmp_path):
    findings = ["better", "better", "worse", "inconclusive", "reported", "no_worse"]
    results = {
        f"e{k}": result([saved_row(finding=finding)], [incr.mean("y", better="higher")])
        for k, finding in enumerate(findings, 1)
    }
    found = recorded(tmp_path, results)
    for line in found.lines:
        assert (line.wins, line.losses, line.judged) == (2, 1, 5)
    assert [one.finding for one in found.experiments] == findings


def test_a_metric_without_a_direction_is_not_judged(tmp_path):
    findings = ["higher", "higher", "lower", "inconclusive", "inconclusive"]
    results = {
        f"e{k}": result([saved_row(finding=finding)]) for k, finding in enumerate(findings, 1)
    }
    for line in recorded(tmp_path, results).lines:
        assert (line.included, line.wins, line.losses, line.judged) == (5, 0, 0, 0)


def test_one_experiment_gives_no_average(tmp_path):
    one = recorded(tmp_path / "one", differences(DIFFS[:1], ERRORS[:1]))
    for line in one.lines:
        assert (line.included, line.average, line.reason) == (1, None, "too_few_experiments")
    assert one.experiments[0].diff == 0.9

    two = recorded(tmp_path / "two", differences(DIFFS[:2], ERRORS[:2]))
    assert lines(two)["diff"].average == pytest.approx(0.3, rel=1e-12)
    assert noted(two)["few_experiments"] == ["e1", "e2"]


def test_a_record_as_of_a_day_reads_what_was_saved_before_it(tmp_path):
    store = stored(tmp_path, differences(DIFFS[:2], ERRORS[:2]))
    today = datetime.now(UTC).date()
    asked = table(["e1", "e2"])
    past = incr.program.record(store, asked, "y", before=today - timedelta(days=1))
    assert [one.reason for one in past.experiments] == ["no_run", "no_run"]
    later = incr.program.record(store, asked, "y", before=today + timedelta(days=2))
    assert [one.reason for one in later.experiments] == [None, None]
    assert lines(later)["diff"].average == pytest.approx(0.3, rel=1e-12)


@pytest.mark.parametrize(("size", "shown"), [(0.9, False), (0.4, True)])
def test_skewed_lifts_withhold_the_range(tmp_path, size, shown):
    logs = [size * y for y in (0.0, 0.2, 0.4, 0.8, 1.2, 1.7)]
    errors = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]  # each lift's arms read within the noise limit
    mean, error, lean = lift_by_hand(logs, errors, errors)
    assert (0.05 < lean <= 0.15) if shown else (0.15 < lean <= 0.3)
    found = recorded(tmp_path, lifted(logs, errors, errors))
    line = lines(found)["lift"]
    assert line.average == pytest.approx(math.expm1(mean), rel=1e-9)
    assert ("skewed_lifts" in noted(found)) is shown
    if shown:
        assert line.reason is None
        assert line.average_lower is not None and line.average_upper is not None
    else:
        assert (line.average_lower, line.average_upper) == (None, None)
        assert line.reason == "lifts_too_skewed"
    diff = lines(found)["diff"]
    assert diff.average_lower < diff.average < diff.average_upper


def test_a_metric_that_no_result_declares_is_refused_by_name(tmp_path):
    results = differences(DIFFS[:3], ERRORS[:3])
    names = pl.DataFrame({"experiment": list(results)})
    with pytest.raises(IncrementError) as refused:
        incr.program.record(stored(tmp_path, results), names, "minute")
    error = refused.value
    assert (error.code, error.field, error.value) == ("unknown_metric", "metric", "minute")
    assert error.allowed == ("y",)
    assert error.route == "metric=<one of 'y'>"


def test_a_metric_is_not_refused_where_no_result_was_read(tmp_path):
    names = pl.DataFrame({"experiment": ["e1"]})
    found = incr.program.record(stored(tmp_path, {}), names, "minute")
    assert [one.reason for one in found.experiments] == ["no_run"]


def test_an_invalid_before_is_refused_before_any_result_is_read():
    names = pl.DataFrame({"experiment": ["e1"]})
    with pytest.raises(IncrementError) as refused:
        incr.program.record(Untouched(), names, "y", before="March 1st")
    error = refused.value
    assert (error.code, error.field, error.route) == (
        "invalid_option",
        "before",
        "before='2025-03-01'",
    )


@pytest.mark.parametrize(
    ("make", "kind"),
    [(pd.DataFrame, pd.DataFrame), (pl.DataFrame, pl.DataFrame)],
    ids=["pandas", "polars"],
)
def test_the_frames_come_back_in_the_library_the_table_came_in(tmp_path, make, kind):
    results = differences(DIFFS[:3], ERRORS[:3])
    found = incr.program.record(stored(tmp_path, results), make({"experiment": list(results)}), "y")
    assert isinstance(found.to_frame(), kind)
    assert isinstance(found.estimates(), kind)


def test_experiments_left_out_on_both_scales_are_named_by_reason(tmp_path):
    results = differences(DIFFS[:5], ERRORS[:5])
    results["bad"] = result([saved_row(diff=9.0)], sample_ratio=MISMATCH)
    names = pl.DataFrame({"experiment": [*results, "gone"]})
    text = str(incr.program.record(stored(tmp_path, results), names, "y"))
    assert "left out: " in text
    assert "'bad'" in text and "'gone'" in text


def test_at_most_five_experiments_are_named_for_each_reason(tmp_path):
    results = differences(DIFFS[:5], ERRORS[:5])
    names = pl.DataFrame({"experiment": [f"e{k}" for k in range(1, 14)]})
    text = str(incr.program.record(stored(tmp_path, results), names, "y"))
    assert "'e10'" in text and "'e11'" not in text and "3 more" in text
    assert "'e13'" not in text


def test_a_lift_withheld_as_skewed_says_that_its_model_would_not_integrate(tmp_path, monkeypatch):
    def unresolved(y, se):
        raise ArithmeticError("Cannot resolve requested quantile in effect units")

    monkeypatch.setattr("increment.program.effects.fit", unresolved)
    logs = [0.9 * y for y in (0.0, 0.2, 0.4, 0.8, 1.2, 1.7)]
    errors = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    found = recorded(tmp_path, lifted(logs, errors, errors))
    assert lines(found)["lift"].reason == "lifts_too_skewed"
    notes = {note.code: note for note in found.notes}
    assert notes["model_not_integrated"].details["scales"] == ["lift"]


def test_a_table_with_a_repeated_name_is_refused(tmp_path):
    with pytest.raises(incr.IncrementError) as refused:
        incr.program.record(incr.Store(tmp_path), table(["a", "b", "a"]), "y")
    assert refused.value.code == "ambiguous_labels"
    assert list(refused.value.details["rows"]) == [1, 3]


def pooled(data):
    found = incr.heterogeneity.test(data)
    return {
        row.scale: (row.segments, row.pooled, row.pooled_lower, row.pooled_upper)
        for row in found.rows
    }


def test_a_records_estimates_pool_as_a_table_of_them_does(tmp_path):
    zero = saved_row(
        control=0.0, lift=None, log_lift_se=None, reason="nonpositive_mean", extra={}, diff=0.4
    )
    looked = result(
        [saved_row(diff=5.0, lift=0.5)], sequential=incr.Sequential(method="asymptotic")
    )
    plain = {
        f"e{k}": result([saved_row(diff=d, lift=d / 10, arm_errors=False)])
        for k, d in enumerate([1.0, 2.0, -0.5], 1)
    }
    results = plain | {
        "zero": result([zero]),
        "bad": result([saved_row(diff=9.0)], sample_ratio=MISMATCH),
        "looked": looked,
    }
    record = recorded(tmp_path, results)

    typed = pl.DataFrame(
        {
            "experiment": ["e1", "e2", "e3", "zero"],
            "diff": [1.0, 2.0, -0.5, 0.4],
            "diff_se": [0.5] * 4,
            "lift": [0.1, 0.2, -0.05, None],
            "log_lift_se": [0.04, 0.04, 0.04, None],
            "n_control": [5000] * 4,
            "n_treatment": [5000] * 4,
            "control": [10.0, 10.0, 10.0, 0.0],
        }
    )
    got = pooled(record.estimates())
    assert got["diff"] == pytest.approx(pooled(typed)["diff"], rel=1e-12)
    assert got["lift"] == pytest.approx(pooled(typed.head(3))["lift"], rel=1e-12)

    frame = record.to_frame(backend="polars")
    assert frame.columns == [
        "experiment",
        "diff",
        "diff_se",
        "lift",
        "log_lift_se",
        "finding",
        "monitored",
        "plain",
        "launched",
        "units",
        "corrected",
        "reason",
    ]
    assert frame["experiment"].to_list() == list(results)
    assert frame["reason"].to_list() == [None, None, None, None, "allocation_mismatch", None]
    assert frame.filter(pl.col("monitored"))["experiment"].to_list() == ["looked"]


UNITS_TWO = [0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 2.0]


def tracked(tmp_path, results, columns):
    """The record of a table with the given columns, its experiments read from saved results."""
    frame = pl.DataFrame(columns)
    return incr.program.record(stored(tmp_path, results), frame, "y")


def test_shipped_adds_up_units_times_effects(tmp_path):
    case = fixture_case("mixed_sizes")
    results = differences(case["y"], case["se"])
    found = tracked(tmp_path, results, {"experiment": list(results), "units": UNITS_TWO})
    shipped = found.shipped
    expected = case["weighted_total"]["two"]
    width = expected["upper"] - expected["lower"]
    assert shipped.reason is None
    assert shipped.total == pytest.approx(expected["total"], rel=1e-3)
    assert (shipped.lower, shipped.upper) == pytest.approx(
        (expected["lower"], expected["upper"]), abs=3e-3 * width
    )
    y = case["y"]
    assert shipped.measured == pytest.approx(60 * y[3] + 2 * y[7], rel=1e-12)
    assert (shipped.launched, shipped.counted) == (2, 2)
    by_name = {line.experiment: line for line in found.experiments}
    for k in range(1, 9):
        line = by_name[f"e{k}"]
        if k in (4, 8):
            assert line.corrected is not None and math.isfinite(line.corrected)
        else:
            assert line.corrected is None
    c4, c8 = by_name["e4"].corrected, by_name["e8"].corrected
    assert c4 is not None and c8 is not None
    assert shipped.total == pytest.approx(60 * c4 + 2 * c8, rel=1e-6)


RAN = ["e1", "e2", "e3"]


@pytest.mark.parametrize(
    ("columns", "launched", "counted", "flags", "named"),
    [
        pytest.param(
            {"units": [10.0, 20.0, None]},
            2,
            2,
            [True, True, False],
            {},
            id="units_alone",
        ),
        pytest.param(
            {"launched": [True, True, False], "units": [10.0, None, 5.0]},
            2,
            1,
            [True, True, False],
            {"launched_without_units": ["e2"]},
            id="launched_without_units",
        ),
        pytest.param(
            {"launched": [True, True, False], "units": [10.0, 20.0, 30.0]},
            2,
            2,
            [True, True, False],
            {},
            id="units_on_unlaunched",
        ),
    ],
)
def test_what_is_launched(tmp_path, columns, launched, counted, flags, named):
    results = differences(DIFFS[:3], ERRORS[:3])
    found = tracked(tmp_path, results, {"experiment": RAN, **columns})
    assert (found.shipped.launched, found.shipped.counted) == (launched, counted)
    assert [line.launched for line in found.experiments[: len(flags)]] == flags
    assert {
        code: names for code, names in noted(found).items() if code.startswith("launched")
    } == named


def test_a_launch_with_no_saved_run_is_left_out(tmp_path):
    results = differences(DIFFS[:3], ERRORS[:3])
    columns = {
        "experiment": [*RAN, "e4"],
        "launched": [True, True, False, True],
        "units": [10.0, 20.0, 0.0, 5.0],
    }
    found = tracked(tmp_path, results, columns)
    assert (found.shipped.launched, found.shipped.counted) == (3, 2)
    assert [line.launched for line in found.experiments] == [True, True, False, True]
    assert noted(found)["launched_left_out"] == ["e4"]


def test_a_launch_with_a_lift_and_no_difference_is_named_and_not_counted(tmp_path):
    results = differences(DIFFS[:3], ERRORS[:3])
    results["e2"] = result([saved_row(arm_errors=False, diff=DIFFS[1], diff_se=None)])
    columns = {"experiment": RAN, "launched": [True, True, True], "units": [10.0, 20.0, 30.0]}
    found = tracked(tmp_path, results, columns)
    by_name = {line.experiment: line for line in found.experiments}
    assert by_name["e2"].lift is not None
    assert noted(found)["launched_left_out"] == ["e2"]
    assert (found.shipped.launched, found.shipped.counted) == (3, 2)
    assert by_name["e2"].corrected is None


def test_launched_with_no_units_is_no_launches(tmp_path):
    results = differences(DIFFS[:3], ERRORS[:3])
    columns = {"experiment": RAN, "launched": [True, True, True], "units": [0.0, 0.0, None]}
    shipped = tracked(tmp_path, results, columns).shipped
    assert (shipped.reason, shipped.launched, shipped.counted) == ("no_launches", 3, 0)


def test_a_note_names_every_experiment_though_the_print_shortens_it(tmp_path):
    names = [f"checkout {k:02d}" for k in range(1, 13)]
    results = {
        name: result([saved_row(arm_errors=False, diff=0.1 * k, diff_se=0.5)])
        for k, name in enumerate(names, 1)
    }
    store = stored(tmp_path, results)
    table = pl.DataFrame({"experiment": names, "launched": [True] * 12})
    found = incr.program.record(store, table, "y")
    assert noted(found)["launched_without_units"] == names
    text = repr(found)
    assert all(repr(name) in text for name in names[:5])
    assert all(repr(name) not in text for name in names[5:])
    assert "and 7 more" in text


def test_one_experiment_on_diff_is_too_few_for_a_total(tmp_path):
    results = differences(DIFFS[:1], ERRORS[:1])
    columns = {"experiment": ["e1"], "launched": [True], "units": [10.0]}
    shipped = tracked(tmp_path, results, columns).shipped
    assert shipped.reason == "too_few_experiments"
    assert (shipped.total, shipped.lower, shipped.upper) == (None, None, None)
    assert shipped.measured == pytest.approx(10.0 * DIFFS[0], rel=1e-12)
    assert (shipped.launched, shipped.counted) == (1, 1)


def windowed(windows):
    """Six experiments, each read over the window given: 7 days, "all" (a date), or nothing said."""
    out = {}
    for k, (d, s, window) in enumerate(zip(DIFFS, ERRORS, windows, strict=True), 1):
        metric = incr.mean("y", days=window) if isinstance(window, int) else incr.mean("y")
        out[f"e{k}"] = result(
            [saved_row(arm_errors=False, diff=d, diff_se=s)],
            metrics=[metric],
            date="day" if window == "all" else None,
        )
    return out


@pytest.mark.parametrize(
    ("windows", "days"),
    [
        pytest.param([7] * 6, 7, id="all_say_seven"),
        pytest.param([7, 7, 7, 7, 7, None], 7, id="one_says_nothing"),
        pytest.param(["all"] * 6, None, id="no_whole_number"),
    ],
)
def test_shipped_days_is_the_one_whole_number_the_results_say(tmp_path, windows, days):
    results = windowed(windows)
    found = tracked(tmp_path, results, {"experiment": list(results), "units": [10.0] * 6})
    assert found.shipped.days == days


class Untouched:
    """A store that must not be read: a refused table is refused before any result is."""

    def runs(self, name):
        raise AssertionError("the store was read")

    def load(self, name, *, before=None):
        raise AssertionError("the store was read")


@pytest.mark.parametrize("third", [np.inf, 10**400], ids=["infinite", "too_large_for_a_float"])
def test_bad_units_are_refused_together_before_the_store_is_read(tmp_path, third):
    results = differences(DIFFS[:3], ERRORS[:3])
    units = pd.Series([-1.0, 10.0, third], dtype=object)
    frame = pd.DataFrame({"experiment": list(results), "units": units})
    with pytest.raises(IncrementError) as refused:
        incr.program.record(Untouched(), frame, "y")
    assert refused.value.code == "out_of_range"
    assert refused.value.value == (-1.0, math.inf)
    assert refused.value.details["rows"] == (1, 3)
    assert refused.value.details["experiments"] == ("e1", "e3")


@pytest.mark.parametrize(
    ("units", "value", "named"),
    [
        pytest.param(["ten", "20", "30"], ("ten", "20", "30"), ("e1", "e2", "e3"), id="text"),
        pytest.param([True, 20.0, 30.0], True, ("e1",), id="flag"),
    ],
)
def test_units_that_are_not_numbers_are_refused_by_name(tmp_path, units, value, named):
    results = differences(DIFFS[:3], ERRORS[:3])
    frame = pd.DataFrame({"experiment": list(results), "units": pd.Series(units, dtype=object)})
    with pytest.raises(IncrementError) as refused:
        incr.program.record(stored(tmp_path, results), frame, "y")
    assert refused.value.code == "invalid_option"
    assert refused.value.value == value
    assert refused.value.details["experiments"] == named
    assert refused.value.route.startswith("experiments=")


def test_units_as_decimals_are_read_as_numbers(tmp_path):
    results = differences(DIFFS[:3], ERRORS[:3])
    columns = {"experiment": RAN, "units": [Decimal("10"), Decimal("20"), Decimal("30")]}
    found = tracked(tmp_path, results, columns)
    assert [line.units for line in found.experiments] == [10.0, 20.0, 30.0]
    assert found.shipped.launched == 3


def test_no_units_column_means_no_launches(tmp_path):
    results = differences(DIFFS[:3], ERRORS[:3])
    found = tracked(tmp_path, results, {"experiment": list(results)})
    assert found.shipped.reason == "no_launches"
    assert (found.shipped.launched, found.shipped.counted) == (0, 0)


def test_a_launch_that_is_not_true_or_false_is_refused(tmp_path):
    results = differences(DIFFS[:3], ERRORS[:3])
    columns = {"experiment": list(results), "launched": [1, 0, 1], "units": [10.0, 20.0, 30.0]}
    with pytest.raises(IncrementError) as refused:
        tracked(tmp_path, results, columns)
    assert refused.value.code == "invalid_option"
    assert refused.value.value == (1, 0, 1)
    assert refused.value.details["experiments"] == ("e1", "e2", "e3")
    assert refused.value.details["rows"] == (1, 2, 3)
    assert refused.value.route.startswith("experiments=")


def test_a_pandas_launch_column_with_a_missing_value_is_read(tmp_path):
    results = differences(DIFFS[:4], ERRORS[:4])
    z = np.array([2.5, 0.1, 2.0])
    frame = pd.DataFrame(
        {
            "experiment": list(results),
            "launched": [*(z > 1.96), None],
            "units": [10.0, 20.0, 30.0, 40.0],
        }
    )
    found = incr.program.record(stored(tmp_path, results), frame, "y")
    assert [line.launched for line in found.experiments] == [True, False, True, False]
    assert (found.shipped.launched, found.shipped.counted) == (2, 2)


def test_a_warehouse_measure_of_another_kind_is_left_out_of_the_record(tmp_path, con):
    units = [f"u{i:03d}" for i in range(200)]
    at = [datetime(2025, 3, 3, 9) + timedelta(hours=i) for i in range(200)]
    log = pl.DataFrame(
        {"user": units, "arm": ["a" if i % 2 else "b" for i in range(200)], "at": at}
    )
    events = pl.DataFrame(
        {
            "user": [u for u in units for _ in range(2)],
            "ts": [t + offset for t in at for offset in (timedelta(days=1), timedelta(days=20))],
            "amount": [v for i in range(200) for v in (float(i % 5 + 1), 100.0)],
        }
    )
    con.create_table("log", log.to_arrow())
    con.create_table("events", events.to_arrow())
    source = measure.Events(con.table("events"), time="ts")
    total = measure.total(source, column="amount", days=14, missing="skip")
    average = measure.daily_average(source, column="amount", days=14, missing="skip")

    def analysed(window):
        data = incr.Exposures(
            con.table("log"),
            unit="user",
            arm="arm",
            exposed="at",
            measures={"y": window},
            start=date(2025, 3, 3),
            end=date(2025, 3, 8),
            observed_through=date(2025, 3, 31),
        )
        return incr.analyze(data, control="a", metrics=[incr.mean("y", missing="skip")])

    results = {"total_a": analysed(total), "total_b": analysed(total), "average": analysed(average)}
    found = incr.program.record(stored(tmp_path, results), table(results), "y")
    assert lines(found)["diff"].included == 2
    expected = [row.diff for row in results["total_a"].rows if row.arm == "b"][0]
    assert lines(found)["diff"].average == pytest.approx(expected, rel=1e-12)
    frame = found.to_frame(backend="polars")
    assert frame.filter(pl.col("experiment") == "average")["reason"].to_list() == [
        "other_definition"
    ]


@pytest.fixture
def con():
    return connect()


def test_a_model_that_cannot_be_fitted_costs_only_the_total(tmp_path, monkeypatch):
    def refused(y, se):
        raise ArithmeticError("Cannot resolve requested quantile in effect units")

    monkeypatch.setattr(effects, "fit", refused)
    case = fixture_case("mixed_sizes")
    results = differences(case["y"], case["se"])
    found = tracked(tmp_path, results, {"experiment": list(results), "units": UNITS_TWO})
    shipped = found.shipped
    y = case["y"]
    assert shipped.reason == "model_not_integrated"
    assert (shipped.total, shipped.lower, shipped.upper) == (None, None, None)
    assert shipped.measured == pytest.approx(60 * y[3] + 2 * y[7], rel=1e-12)
    assert (shipped.launched, shipped.counted) == (2, 2)
    assert all(line.corrected is None for line in found.experiments)


def test_a_model_that_cannot_integrate_costs_only_the_total(tmp_path, monkeypatch):
    def unresolved(self, weights):
        raise ArithmeticError("Cannot resolve requested quantile in effect units")

    monkeypatch.setattr(effects.ProgramEffects, "weighted_total", unresolved)
    case = fixture_case("mixed_sizes")
    results = differences(case["y"], case["se"])
    found = tracked(tmp_path, results, {"experiment": list(results), "units": UNITS_TWO})
    shipped = found.shipped
    y = case["y"]
    assert shipped.reason == "model_not_integrated"
    assert (shipped.total, shipped.lower, shipped.upper) == (None, None, None)
    assert shipped.measured == pytest.approx(60 * y[3] + 2 * y[7], rel=1e-12)
    assert (shipped.launched, shipped.counted) == (2, 2)
    assert all(line.corrected is None for line in found.experiments)
    assert lines(found)["diff"].chance_above_zero is not None
