"""`incr.program.record`: a programme's track record over saved experiment results."""

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment.errors import IncrementError, refuse
from increment.program import effects

from .program_support import CASES, MISMATCH, arms_row, result

DIFFS = [0.9, -0.3, 1.6, 0.2, 0.0, 2.4]
ERRORS = [0.5, 0.4, 0.8, 0.3, 0.6, 1.0]
Z = stats.norm.isf(0.025)
NO_LIFT = {"lift": None, "log_lift_se": None, "reason": "nonpositive_mean", "extra": {}}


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
        f"e{k}": result([arms_row(arm_errors=False, diff=d, diff_se=s, **fields)])
        for k, (d, s) in enumerate(zip(diffs, errors, strict=True), 1)
    }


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


def test_a_record_averages_its_experiments_by_their_degrees_of_freedom(tmp_path):
    line = lines(recorded(tmp_path, differences(df=10.0)))["diff"]
    v = np.array(ERRORS) ** 2
    df = v.sum() ** 2 / (v**2 / 10).sum()
    half = stats.t.isf(0.025, df) * math.sqrt(v.sum()) / 6
    assert averaged(line) == pytest.approx((0.8, 0.8 - half, 0.8 + half), rel=1e-12)


def test_a_record_forecasts_the_next_experiment_as_a_dense_grid_does(tmp_path):
    case = CASES["ten"]
    line = lines(recorded(tmp_path, differences(case["y"], case["se"])))["diff"]
    expected = case["next_effect"]
    width = expected["upper"] - expected["lower"]
    assert line.chance_above_zero == pytest.approx(expected["probability_increase"], abs=3e-3)
    assert (line.next_lower, line.next_upper) == pytest.approx(
        (expected["lower"], expected["upper"]), abs=3e-3 * width
    )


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
        one = arms_row(
            treatment=10.0 * math.exp(y), lift=math.expm1(y), log_lift_se=error, df=d, extra=arms
        )
        results[name] = result([one], covariate if name == "e3" else None)
    found = recorded(tmp_path, results)

    q_c, q_t = (np.array([pair[i] for pair in rel.values()]) ** 2 for i in (0, 1))
    used = np.array(logs)
    used[:4] -= (q_c - q_t) / 2
    v = np.array(errors) ** 2
    spread = sum(one**2 / d for one, d in zip(v, df, strict=True) if d)
    half = stats.t.isf(0.025, v.sum() ** 2 / spread) * math.sqrt(v.sum()) / 6
    expected = tuple(math.expm1(used.mean() + side) for side in (0.0, -half, half))
    assert averaged(lines(found)["lift"]) == pytest.approx(expected, rel=1e-9)
    # The rows of an experiment are what was used, before the correction.
    first = found.experiments[0]
    assert (first.lift, first.log_lift_se) == pytest.approx((math.expm1(0.09), 0.07), rel=1e-12)
    assert first.corrected is None


def looked(controls, treatments, ses):
    """One experiment with looks per pair of arm averages, each arm with the error given."""
    out = {}
    for k, (c, t, se) in enumerate(zip(controls, treatments, ses, strict=True), 1):
        arms = {"control_se": se[0], "treatment_se": se[1]}
        one = arms_row(control=c, treatment=t, diff=t - c, lift=t / c - 1, extra=arms)
        out[f"e{k}"] = result([one], sequential=incr.Sequential(method="asymptotic"))
    return out


def test_monitored_experiments_enter_as_measured(tmp_path):
    diffs = [2.0, 2.5, 3.0] * 4
    results = looked([10.0] * 12, [10.0 + d for d in diffs], [(0.3, 0.4)] * 12)
    columns = {"experiment": list(results), "units": [10.0] * 4 + [None] * 8}
    found = tracked(tmp_path, results, columns)
    for line in found.lines:
        assert line.next_lower is not None and line.next_upper is not None
    assert lines(found)["diff"].average == pytest.approx(sum(diffs) / 12, rel=1e-12)
    assert found.shipped.total is not None
    assert noted(found)["monitored"] == list(results)


def test_a_note_on_looks_says_which_scale_it_is_of(tmp_path):
    results = looked([10.0] * 11, [12.0] * 11, [(0.3, 0.4)] * 11)
    # A control average of zero has no lift: nine lifts, eleven differences.
    results |= dict.fromkeys(["e1", "e2"], result([arms_row(control=0.0, **NO_LIFT)]))
    found = recorded(tmp_path, results)
    scales = {note.code: note.details.get("scales") for note in found.notes}
    assert sorted(scales["monitored"]) == ["diff", "lift"]
    assert scales["few_experiments"] == ["lift"]
    assert noted(found)["no_lift"] == ["e1", "e2"]
    assert noted(found)["monitored"] == list(results)[2:]


def test_a_lift_forecast_is_given_as_a_lift(tmp_path):
    case = CASES["ten"]
    corrected = [y / 10 for y in case["y"]]  # a tenth, as the model scales: errors a lift can have
    # (control, treatment) relative variances summing to 0.01
    q = [(0.009, 0.001), (0.001, 0.009)] * 5
    lean = [(q_c - q_t) / 2 for q_c, q_t in q]
    treatments = [10.0 * math.exp(y + d) for y, d in zip(corrected, lean, strict=True)]
    ses = [
        (10.0 * math.sqrt(q_c), t * math.sqrt(q_t))
        for t, (q_c, q_t) in zip(treatments, q, strict=True)
    ]
    line = lines(recorded(tmp_path, looked([10.0] * 10, treatments, ses)))["lift"]
    expected = case["next_effect"]
    width = (expected["upper"] - expected["lower"]) / 10
    assert line.chance_above_zero == pytest.approx(expected["probability_increase"], abs=3e-3)
    assert (math.log1p(line.next_lower), math.log1p(line.next_upper)) == pytest.approx(
        (expected["lower"] / 10, expected["upper"] / 10), abs=3e-3 * width
    )


NOISY = looked([0.001], [10.0], [(0.018, 0.3)])["e1"]  # its logarithm's error is too large


def test_a_lift_too_noisy_to_read_costs_nothing_else(tmp_path):
    five = differences(DIFFS[:5], ERRORS[:5])
    found = recorded(tmp_path / "six", five | {"e6": NOISY})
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


def test_a_store_that_cannot_be_read_stops_the_call():
    with pytest.raises(incr.IncrementError) as refused:
        incr.program.record(Unreadable(), table(["e1"]), "y")
    assert refused.value.code == "unreadable"


def test_a_folder_in_place_of_a_store_is_refused(tmp_path):
    with pytest.raises(incr.IncrementError) as refused:
        incr.program.record(str(tmp_path), table(["e1"]), "y")
    assert (refused.value.code, refused.value.field) == ("invalid_option", "store")


def test_a_chance_is_printed_as_the_nearest_percent(tmp_path, monkeypatch):
    real = effects.fit
    monkeypatch.setattr(
        effects, "fit", lambda *given: replace(real(*given), chance_above_zero=0.979)
    )
    assert "98%" in str(recorded(tmp_path, differences()))


def test_a_result_with_several_arms_and_no_arm_names_one_with_arm(tmp_path):
    two_arms = {"e6": result([arms_row(arm="b"), arms_row(arm="c")])}
    columns = {"experiment": ["e6"], "launched": [True], "units": [1000.0]}
    found = tracked(tmp_path, two_arms, columns)
    assert noted(found)["launched_left_out"] == ["e6"]
    assert [line.reason for line in found.experiments] == ["no_row"]
    assert "'e6'" in str(found)
    assert "arm=" in str(found)


@pytest.mark.parametrize("arm", ["bb", ["b"]], ids=["unknown", "not_a_name"])
def test_an_arm_no_result_has_is_refused_with_those_there_are(tmp_path, arm):
    results = {"e1": result([arms_row(arm="b")]), "e2": result([arms_row(arm="c")])}
    with pytest.raises(IncrementError) as refused:
        recorded(tmp_path, results, arm=arm)
    assert (refused.value.code, refused.value.field) == ("invalid_option", "arm")
    assert refused.value.allowed == ("b", "c")
    assert refused.value.route == "arm=<one of 'b', 'c'>"


def test_an_arm_that_some_results_have_is_read(tmp_path):
    results = {"e1": result([arms_row(arm="b")]), "e2": result([arms_row(arm="c")])}
    found = recorded(tmp_path, results, arm="b")
    assert [line.reason for line in found.experiments] == [None, "no_row"]


@pytest.mark.parametrize(
    ("better", "findings", "counts"),
    [
        ("higher", "better better worse inconclusive reported no_worse", (2, 1, 5)),
        (None, "higher higher lower inconclusive inconclusive", (0, 0, 0)),
    ],
)
def test_wins_are_the_rows_found_better_where_the_metric_has_a_direction(
    tmp_path, better, findings, counts
):
    findings = findings.split()
    results = {
        f"e{k}": result([arms_row(finding=finding)], [incr.mean("y", better=better)])
        for k, finding in enumerate(findings, 1)
    }
    found = recorded(tmp_path, results)
    for line in found.lines:
        assert line.included == len(findings)
        assert (line.wins, line.losses, line.judged) == counts
    assert [one.finding for one in found.experiments] == findings


def test_one_experiment_gives_no_average(tmp_path):
    columns = {"experiment": ["e1"], "units": [10.0]}
    one = tracked(tmp_path / "one", differences(DIFFS[:1], ERRORS[:1]), columns)
    for line in one.lines:
        assert (line.included, line.average, line.reason) == (1, None, "too_few_experiments")
    shipped = one.shipped
    assert (shipped.total, shipped.reason) == (None, "too_few_experiments")
    assert shipped.measured == pytest.approx(10.0 * DIFFS[0], rel=1e-12)
    assert (shipped.launched, shipped.counted) == (1, 1)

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


def test_a_metric_that_no_result_declares_is_refused_by_name(tmp_path):
    results = differences(DIFFS[:3], ERRORS[:3])
    with pytest.raises(IncrementError) as refused:
        incr.program.record(stored(tmp_path, results), table(results), "minute")
    error = refused.value
    assert (error.code, error.field, error.value) == ("unknown_metric", "metric", "minute")
    assert error.allowed == ("y",)
    assert error.route == "metric=<one of 'y'>"
    empty = incr.program.record(stored(tmp_path / "empty", {}), table(results), "minute")
    assert [one.reason for one in empty.experiments] == ["no_run"] * 3


def test_an_invalid_before_is_refused_before_any_result_is_read():
    with pytest.raises(IncrementError) as refused:
        incr.program.record(Untouched(), table(["e1"]), "y", before="March 1st")
    error = refused.value
    assert (error.code, error.field, error.route) == (
        "invalid_option",
        "before",
        "before='2025-03-01'",
    )


def test_the_frames_come_back_in_the_library_the_table_came_in(tmp_path):
    results = differences(DIFFS[:3], ERRORS[:3])
    names = pd.DataFrame({"experiment": list(results)})  # polars is what there is by default
    found = incr.program.record(stored(tmp_path, results), names, "y")
    assert isinstance(found.to_frame(), pd.DataFrame)
    assert isinstance(found.estimates(), pd.DataFrame)


def test_a_reason_of_a_statistic_of_your_own_is_printed_as_it_is():
    data = pl.DataFrame(
        {"user": ["u0", "u1", "u2", "u3"], "arm": ["a", "b", "a", "b"], "y": [1.0, 2.0, 3.0, 4.0]}
    )
    windy = incr.custom(
        "y", lambda treatment, control: {"reason": "the windows were too short"}, name="own"
    )
    saved = incr.analyze(data, arm="arm", control="a", unit="user", metrics=[windy])
    found = incr.program.record(Kept({"e1": saved}), table(["e1"]), "own")
    (left,) = [line for line in repr(found).splitlines() if line.startswith("left out")]
    assert "'e1'" in left and "the windows were too short" in left
    assert "the windows were too short" in found._repr_html_()


def test_experiments_left_out_are_counted_and_named_by_reason(tmp_path):
    results = differences(DIFFS[:5], ERRORS[:5])
    results["bad"] = result([arms_row(diff=9.0)], sample_ratio=MISMATCH)
    names = [*results, *(f"gone {k}" for k in range(8))]
    found = recorded(tmp_path, results, names)
    line = lines(found)["diff"]
    assert (line.experiments, line.included) == (14, 5)
    assert line.average == pytest.approx(sum(DIFFS[:5]) / 5, rel=1e-12)
    assert [one.experiment for one in found.experiments] == names
    reasons = [None] * 5 + ["allocation_mismatch"] + ["no_run"] * 8
    assert [one.reason for one in found.experiments] == reasons
    text = str(found)
    assert "'bad'" in text and "'gone 4'" in text and "3 more" in text
    assert "'gone 5'" not in text


@pytest.mark.parametrize(
    ("names", "said"),
    [(["a", "b", "a"], "'a'"), ([None, "b"], "a row has no name")],
    ids=["repeated", "missing"],
)
def test_a_table_with_a_repeated_or_missing_name_is_refused(names, said):
    with pytest.raises(incr.IncrementError) as refused:
        incr.program.record(Untouched(), pl.DataFrame({"experiment": names}), "y")
    assert refused.value.code == "ambiguous_labels"
    assert (refused.value.field, refused.value.value) == ("experiments", "experiment")
    assert said in refused.value.reason


def pooled(data):
    found = incr.heterogeneity.test(data)
    return {
        row.scale: (row.segments, row.pooled, row.pooled_lower, row.pooled_upper)
        for row in found.rows
    }


def test_a_records_estimates_pool_as_a_table_of_them_does(tmp_path):
    zero = arms_row(control=0.0, diff=0.4, **NO_LIFT)
    looked = result([arms_row(diff=5.0, lift=0.5)], sequential=incr.Sequential(method="asymptotic"))
    plain = {
        f"e{k}": result([arms_row(diff=d, lift=d / 10, arm_errors=False)])
        for k, d in enumerate([1.0, 2.0, -0.5], 1)
    }
    results = plain | {
        "zero": result([zero]),
        "bad": result([arms_row(diff=9.0)], sample_ratio=MISMATCH),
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
    given = "experiment diff diff_se lift log_lift_se finding monitored plain launched units"
    assert frame.columns == [*given.split(), "corrected", "reason"]
    assert frame["experiment"].to_list() == list(results)
    assert frame["reason"].to_list() == [None, None, None, None, "allocation_mismatch", None]
    assert frame.filter(pl.col("monitored"))["experiment"].to_list() == ["looked"]


UNITS_TWO = [0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 2.0]


def tracked(tmp_path, results, columns):
    """The record of a table with the given columns, its experiments read from saved results."""
    frame = pl.DataFrame(columns)
    return incr.program.record(stored(tmp_path, results), frame, "y")


def test_shipped_adds_up_units_times_effects(tmp_path):
    case = CASES["mixed_sizes"]
    results = differences(case["y"], case["se"])
    found = tracked(tmp_path, results, {"experiment": list(results), "units": UNITS_TWO})
    shipped = found.shipped
    expected = case["weighted_total"]["two"]
    assert shipped.reason is None
    assert shipped.total == pytest.approx(expected["total"], rel=1e-3)
    y = case["y"]
    assert shipped.measured == pytest.approx(60 * y[3] + 2 * y[7], rel=1e-12)
    assert (shipped.launched, shipped.counted) == (2, 2)
    corrected = {one.experiment: one.corrected for one in found.experiments if one.corrected}
    assert list(corrected) == ["e4", "e8"]
    assert shipped.total == pytest.approx(60 * corrected["e4"] + 2 * corrected["e8"], rel=1e-9)


RAN = ["e1", "e2", "e3"]


@pytest.mark.parametrize(
    ("table", "counts", "flags", "named"),
    [
        pytest.param(
            pl.DataFrame({"experiment": RAN, "units": [10.0, 20.0, None]}),
            (2, 2),
            [True, True, False],
            {},
            id="units_alone",
        ),
        pytest.param(
            pl.DataFrame({"experiment": RAN, "units": [Decimal(10), Decimal(20), Decimal(30)]}),
            (3, 3),
            [True, True, True],
            {},
            id="units_as_decimals",
        ),
        pytest.param(
            pl.DataFrame(
                {"experiment": RAN, "launched": [True, True, False], "units": [10.0, None, 5.0]}
            ),
            (2, 1),
            [True, True, False],
            {"launched_without_units": ["e2"]},
            id="without_units_and_units_on_unlaunched",
        ),
        pytest.param(
            pl.DataFrame({"experiment": RAN, "launched": [True] * 3, "units": [0.0, 0.0, None]}),
            (3, 0),
            [True, True, True],
            {"launched_without_units": RAN},
            id="none_has_units",
        ),
        pytest.param(
            pl.DataFrame({"experiment": RAN}), (0, 0), [None, None, None], {}, id="names_alone"
        ),
        pytest.param(
            pl.DataFrame({"experiment": [*RAN, "gone"], "units": [10.0, 20.0, 0.0, 5.0]}),
            (3, 2),
            [True, True, False, True],
            {"launched_left_out": ["gone"]},
            id="no_saved_run",
        ),
        pytest.param(
            pd.DataFrame(
                {
                    "experiment": RAN,
                    "launched": pd.Series([np.True_, np.False_, None], dtype=object),
                    "units": [10.0, 20.0, 30.0],
                }
            ),
            (1, 1),
            [True, False, False],
            {},
            id="pandas_with_a_missing_launch",
        ),
    ],
)
def test_what_is_launched(tmp_path, table, counts, flags, named):
    store = stored(tmp_path, differences(DIFFS[:3], ERRORS[:3]))
    found = incr.program.record(store, table, "y")
    assert (found.shipped.launched, found.shipped.counted) == counts
    assert (found.shipped.reason == "none_counted") == (counts[1] == 0)
    assert [line.launched for line in found.experiments] == flags
    assert {
        code: names for code, names in noted(found).items() if code.startswith("launched")
    } == named


def test_a_launch_with_a_lift_and_no_difference_is_named_and_not_counted(tmp_path):
    results = differences(DIFFS[:3], ERRORS[:3])
    results["e2"] = result([arms_row(arm_errors=False, diff=DIFFS[1], diff_se=None)])
    columns = {"experiment": RAN, "launched": [True, True, True], "units": [10.0, 20.0, 30.0]}
    found = tracked(tmp_path, results, columns)
    by_name = {line.experiment: line for line in found.experiments}
    assert by_name["e2"].lift is not None
    assert noted(found)["launched_left_out"] == ["e2"]
    assert (found.shipped.launched, found.shipped.counted) == (3, 2)
    assert by_name["e2"].corrected is None


def test_a_note_names_every_experiment_though_the_print_shortens_it(tmp_path):
    results = differences(DIFFS * 2, ERRORS * 2)
    found = tracked(tmp_path, results, {"experiment": list(results), "launched": [True] * 12})
    assert noted(found)["launched_without_units"] == list(results)
    assert "'e5' and 7 more" in str(found)


class Kept:
    """Results held in memory, as a store of results holds them."""

    def __init__(self, results):
        self.results = results

    def runs(self, name):
        return [name] if name in self.results else []

    def load(self, name, *, before=None):
        return self.results[name]


class Untouched:
    """A store that must not be read: a refused table is refused before any result is."""

    def runs(self, name):
        raise AssertionError("the store was read")

    def load(self, name, *, before=None):
        raise AssertionError("the store was read")


@pytest.mark.parametrize(
    ("column", "given", "code", "faulty"),
    [
        ("units", [-1.0, 10.0, -2.0], "out_of_range", ("e1", "e3")),
        ("units", [np.inf, 20.0, 30.0], "out_of_range", ("e1",)),
        ("units", ["ten", "20", "30"], "invalid_option", RAN),
        ("units", [True, 20.0, 30.0], "invalid_option", ("e1",)),
        ("launched", [1, 0, 1], "invalid_option", RAN),
    ],
    ids=["negative", "infinite", "text", "flag", "launched_as_numbers"],
)
def test_bad_cells_are_refused_together_before_the_store_is_read(column, given, code, faulty):
    frame = pd.DataFrame({"experiment": RAN, column: pd.Series(given, dtype=object)})
    with pytest.raises(IncrementError) as refused:
        incr.program.record(Untouched(), frame, "y")
    error = refused.value
    assert (error.code, error.field, error.value) == (code, "experiments", column)
    assert all(repr(name) in error.reason for name in faulty)
    assert all(repr(name) not in error.reason for name in RAN if name not in faulty)
    assert error.route.startswith("experiments=")


@pytest.mark.parametrize("whole", [True, False], ids=["the_model", "the_total_alone"])
def test_a_model_that_cannot_integrate_costs_only_what_it_gives(tmp_path, monkeypatch, whole):
    real = effects.fit

    def failing(*given):
        if whole:
            raise ArithmeticError("Cannot resolve requested quantile in effect units")
        return replace(real(*given), total=None, total_lower=None, total_upper=None)

    monkeypatch.setattr(effects, "fit", failing)
    y, se = CASES["mixed_sizes"]["y"], CASES["mixed_sizes"]["se"]
    results = differences(y, se)
    found = tracked(tmp_path, results, {"experiment": list(results), "units": UNITS_TWO})
    for line in found.lines:
        assert line.reason == ("model_not_integrated" if whole else None)
        assert line.average_lower < line.average < line.average_upper
        forecast = (line.chance_above_zero, line.next_lower, line.next_upper)
        assert [one is None for one in forecast] == [whole] * 3
    assert lines(found)["diff"].average == pytest.approx(sum(y) / len(y), rel=1e-12)
    shipped = found.shipped
    assert shipped.reason == "model_not_integrated"
    assert (shipped.total, shipped.lower, shipped.upper) == (None, None, None)
    assert shipped.measured == pytest.approx(60 * y[3] + 2 * y[7], rel=1e-12)
    assert (shipped.launched, shipped.counted) == (2, 2)
    assert all(line.corrected is None for line in found.experiments)
