"""`incr.program.record`: a programme's track record over saved experiment results."""

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr

from .program_support import MISMATCH, arms_row, result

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


def test_a_chance_near_zero_is_not_printed_as_none(tmp_path):
    found = recorded(tmp_path, differences([-10.0] * 10, [1.0] * 10))
    assert 0.0 <= lines(found)["diff"].chance_above_zero < 0.01
    assert "chance of under 1%" in str(found)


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


def unusable(kind):
    if kind == "sample_ratio_mismatch":
        return {"e6": result([saved_row()], sample_ratio=MISMATCH)}
    if kind == "no_row":
        return {"e6": result([saved_row(metric="z")], [incr.mean("z")])}
    return {}


@pytest.mark.parametrize("reason", ["no_run", "sample_ratio_mismatch", "no_row"])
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
        f"e{k}": result([saved_row(finding=finding)]) for k, finding in enumerate(findings, 1)
    }
    found = recorded(tmp_path, results)
    for line in found.lines:
        assert (line.wins, line.losses, line.judged) == (2, 1, 5)
    assert [one.finding for one in found.experiments] == findings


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


@pytest.mark.parametrize(("size", "shown"), [(1.0, False), (0.2, True)])
def test_skewed_lifts_withhold_the_range(tmp_path, size, shown):
    logs = [size * y for y in (0.0, 0.2, 0.4, 0.8, 1.2, 1.7)]
    errors = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    mean, error, lean = lift_by_hand(logs, errors, errors)
    assert (0.05 < lean <= 0.15) if shown else lean > 0.15
    found = recorded(tmp_path, lifted(logs, errors, errors))
    line = lines(found)["lift"]
    assert line.average == pytest.approx(math.expm1(mean), rel=1e-9)
    assert ("skewed_lifts" in noted(found)) is shown
    if shown:
        assert line.reason is None
        assert line.average_lower is not None and line.average_upper is not None
    else:
        assert (line.average_lower, line.average_upper) == (None, None)
        assert line.reason == "skewed_lifts"
    diff = lines(found)["diff"]
    assert diff.average_lower < diff.average < diff.average_upper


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
    assert frame["reason"].to_list() == [None, None, None, None, "sample_ratio_mismatch", None]
    assert frame.filter(pl.col("monitored"))["experiment"].to_list() == ["looked"]
