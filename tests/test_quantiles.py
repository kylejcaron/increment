"""What a user notices of `incr.quantile`: its interval, its p-value, thin or tied data, its sizing."""

import math
from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from scipy import stats

import increment as incr
from increment import quantiles

LIBRARIES = {"polars": pl.DataFrame, "pandas": pd.DataFrame, "pyarrow": pa.table}
SIX = [8.0, 9.0, 10.0, 12.0, 13.0, 14.0]
Z = 1.959963984540054
MEDIAN, SPEND = incr.quantile("y", 0.5, name="median"), incr.mean("spend")
DRAWN = {"allocation": {"a": 0.5, "b": 0.5}, "scheme": "independent"}
GUARD = {"role": "guardrail", "better": "lower", "margin_lift": 0.05}  # declared in each test


def table(a, b, library=pl.DataFrame, **arms):
    """One row per unit; every arm also has a column whose mean is fine."""
    held = {"a": a, "b": b, **arms}
    arm = [name for name, values in held.items() for _ in values]
    y = [value for values in held.values() for value in values]
    return library({"arm": arm, "y": y, "spend": [float(i % 5 + 1) for i in range(len(y))]})


def analyze(data, *metrics, **given):
    return incr.analyze(data, arm="arm", control="a", metrics=metrics or [MEDIAN], **given)


def waits(n, seed=1, scale=1.0):
    return (scale * np.random.default_rng(seed).lognormal(3.0, 0.5, n)).tolist()


# The ranks and the interval


@pytest.mark.parametrize(
    ("n", "q", "level", "want"),
    [
        (6, 0.5, 0.05, (1, 6)),
        (5, 0.5, 0.05, None),
        (6, 0.5, 2 / 64, (1, 6)),  # a tail of exactly half the level is within it
        (35, 0.9, 0.05, None),
        (36, 0.9, 0.05, (29, 36)),
        (36, 0.1, 0.05, (1, 8)),
    ],
)
def test_the_ranks_leave_half_the_level_on_each_side(n, q, level, want):
    assert quantiles.ranks(n, q, level) == want
    if want:
        most, (low, high) = level / 2 * (1 + 1e-12), want
        assert stats.binom.cdf(low - 1, n, q) <= most < stats.binom.cdf(low, n, q)
        assert stats.binom.sf(high - 1, n, q) <= most < stats.binom.sf(high - 2, n, q)


def test_a_row_by_hand():
    """Six units: the median 11 lies between the least and the largest but for 2 in 64."""
    row = analyze(table(SIX, [2 * x for x in SIX])).rows[0]
    half = math.hypot(math.log(14 / 8) / 2, math.log(14 / 8) / 2)
    assert (row.control, row.treatment, row.n_control, row.n_treatment) == (11.0, 22.0, 6, 6)
    assert (row.scale, row.df, row.diff, row.finding, row.reason) == (
        *("lift", None, None),
        *("higher", None),
    )
    got = [row.lift, row.lift_lower, row.lift_upper, row.se, row.p_value, row.confidence]
    want = [1.0, 2 * math.exp(-half) - 1, 2 * math.exp(half) - 1, half / Z, 2 / 64, 0.95]
    assert got == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize(
    ("declared", "scale", "finding", "p"),
    [
        ({}, 1e6, "higher", 2.0**-19),  # 20 units have ranks from a tail of 2^-20 on each side
        (GUARD, 1e-6, "no_worse", 2.0**-20),  # one side: one tail
        (GUARD, 1e6, "worse", 2.0**-20),  # beyond the margin: the test turned round
    ],
)
def test_two_arms_that_do_not_overlap_give_the_smallest_tail(declared, scale, finding, p):
    metric = incr.quantile("y", 0.5, **declared)
    row = analyze(table(waits(20), waits(20, 2, scale=scale)), metric).rows[0]
    assert row.finding == finding
    assert row.p_value == pytest.approx(p, rel=1e-9)


def test_tied_values_widen_the_interval():
    """Values 2 apart, all repeated: the ends 8 and 12 move out by a quarter of 2 (§3.4)."""
    data = table([8.0, 8, 10, 10, 12, 12], [9.0, 9.5, 10, 11, 11.5, 12])
    row = analyze(data).rows[0]
    apart = math.log(12 / 9) / 2
    assert row.se == pytest.approx(math.hypot(math.log(10 / 7.5), apart) / Z, rel=1e-9)
    assert row.classical_se == pytest.approx(math.hypot(math.log(12 / 8) / 2, apart) / Z, rel=1e-9)


def test_an_interval_that_ties_made_wider_is_noted_with_how_much():
    counts = [float(x) for x in range(1, 9) for _ in range(40)]
    found = analyze(table(counts, counts, c=waits(80)), MEDIAN, incr.mean("spend"))
    notes = {(note.metric, note.arm): note for note in found.notes if note.code == "tied_values"}
    wide = {(row.metric, row.arm): row for row in found.rows if row.metric == MEDIAN.name}
    assert notes.keys() == wide.keys()
    for key, row in wide.items():
        assert notes[key].details == {"times": pytest.approx(row.se / row.classical_se)}
        assert notes[key].details["times"] > 1.05


def test_many_repeated_values_around_the_quantile_need_no_allowance():
    fine = [float(x) for x in range(100, 200) for _ in range(3)]
    found = analyze(table(fine, fine))
    assert found.rows[0].se == found.rows[0].classical_se
    assert not found.notes


# What must not change it


@pytest.mark.parametrize(
    ("declared", "found"), [({}, "higher"), (GUARD | {"margin_lift": 0.5}, "no_worse")]
)
def test_the_p_value_is_the_level_from_which_the_interval_leaves_out_its_null(declared, found):
    metric = incr.quantile("y", 0.5, **declared)
    data = table(waits(80), waits(120, 2, scale=1.25))
    p = analyze(data, metric).rows[0].p_value
    assert 1e-6 < p < 0.3
    seen = [analyze(data, metric, alpha=p * by).rows[0] for by in (0.5, 0.999, 1.001, 1.5)]
    assert [row.finding for row in seen] == ["inconclusive"] * 2 + [found] * 2
    assert {row.p_value for row in seen} == {p}
    widths = [math.log1p(row.lift_upper) - math.log1p(row.lift_lower) for row in seen]
    assert widths == sorted(widths, reverse=True)


def test_a_guard_takes_its_side_from_its_margin_not_from_the_specs_alternative():
    data, guard = table(waits(80), waits(80, 2)), incr.quantile("y", 0.5, **GUARD)
    assert analyze(data, guard, alternative="greater").rows == analyze(data, guard).rows


def test_order_library_scale_and_other_arms_do_not_change_a_row():
    a, b = np.round(waits(300), 1).tolist(), np.round(waits(200, 2), 1).tolist()
    want = analyze(table(a, b)).rows[0]
    mixed = np.random.default_rng(0).permutation(500)
    for library in LIBRARIES.values():
        found = analyze(library(table(a, b)[mixed].to_dict(as_series=False)))
        assert found.rows[0] == want
        assert type(found.to_frame()) is type(library({"y": [1]}))
    assert analyze(table(a, b, c=waits(50))).rows[0] == want
    times = analyze(table([1024 * x for x in a], [1024 * x for x in b])).rows[0]
    assert times.lift == want.lift and times.se == pytest.approx(want.se, rel=1e-9)


def test_a_small_change_on_a_large_offset_is_kept():
    a, b = [1e12 + x for x in range(21)], [1e12 + 5 + x for x in range(21)]
    assert analyze(table(a, b)).rows[0].lift == pytest.approx(5 / (1e12 + 10), rel=1e-3)


def test_missing_values_follow_the_metrics_rule():
    a, b = waits(40), waits(40, 2)
    holes = table([None, *a], [*b, None])
    skipped = analyze(holes, incr.quantile("y", 0.5, missing="skip")).rows[0]
    zeros = analyze(holes, incr.quantile("y", 0.5, missing="zero")).rows[0]
    assert (skipped.n_control, skipped.lift) == (40, analyze(table(a, b)).rows[0].lift)
    assert (zeros.n_control, zeros.lift) == (41, analyze(table([0.0, *a], [*b, 0.0])).rows[0].lift)
    with pytest.raises(incr.InvalidData):
        analyze(holes)


# Data without an answer: the row says why, and the other metrics stand

THIN = {
    "too_few_for_quantile": waits(4),
    "nonpositive_quantile": [0.0, *waits(5)],
    "zero_variance": [7.0] * 30,
    "unreliable_lift": [1e-3, 1e-2, 1e-1, 1e1, 1e2, 1e3],
    "not_representable": [1e-300 * x for x in SIX],
}


@pytest.mark.parametrize(
    ("reason", "role"), [*((reason, None) for reason in THIN), ("too_few_for_quantile", "primary")]
)
def test_a_bad_arm_costs_its_own_row(reason, role):
    good = [1e300 * x for x in SIX] if reason == "not_representable" else SIX
    metric = incr.quantile("y", 0.5, role=role)
    other = incr.mean("spend", role="secondary")
    # A primary has half the level in each arm, for which six units are just enough.
    found = analyze(table(good, THIN[reason], c=good), metric, other, alpha=0.1)
    bad, fine, *means = found.rows
    assert (bad.reason, bad.finding, bad.effect, bad.p_value) == (reason, "unavailable", None, None)
    assert (bad.n_treatment, bad.control) == (len(THIN[reason]), float(np.median(good)))
    assert fine.reason is None and fine.p_value == 1.0
    assert all(row.p_value is not None for row in means)


# The fewest n with 0.9^n at most the tail beyond an end: 0.025 for a change, 0.05 for a guard.
@pytest.mark.parametrize(("declared", "least"), [({}, 36), (GUARD, 29)])
def test_an_arm_that_is_too_small_says_how_many_units_would_do(declared, least):
    slow = incr.quantile("y", 0.9, **declared)
    row = analyze(table(waits(60), waits(20, 2)), slow).rows[0]
    assert (row.n_treatment, row.reason, row.least_units) == (20, "too_few_for_quantile", least)
    assert analyze(table(waits(60), waits(least - 1, 2)), slow).rows[0].least_units == least
    assert analyze(table(waits(60), waits(least, 2)), slow).rows[0].reason != "too_few_for_quantile"


def test_an_arm_without_a_value_or_a_unit_says_so():
    skip = incr.quantile("y", 0.5, missing="skip")
    design = incr.Randomized(allocation={"a": 1, "b": 1, "c": 1})
    found = analyze(table(SIX, [None] * 4), skip, SPEND, design=design)
    assert [row.reason for row in found.rows[:2]] == ["no_values", "no_units"]
    assert found.rows[2].p_value is not None


def test_a_selected_quantile_is_cut_again_at_the_familys_level():
    metrics = [incr.quantile("y", q, name=f"{q}", role="secondary") for q in (0.5, 0.8)]
    found = analyze(table(waits(200), waits(200, 2, scale=1.4)), *metrics, fdr=0.02)
    assert [row.selected for row in found.rows] == [True, True]
    alone = analyze(table(waits(200), waits(200, 2, scale=1.4)), alpha=0.02).rows[0]
    assert found.rows[0].confidence == pytest.approx(0.98)
    assert found.rows[0].lift_lower == alone.lift_lower


# Refusals

LOOKS = {"sequential": incr.Sequential(method="asymptotic"), "design": incr.Randomized(**DRAWN)}
REFUSED = [
    ("alternative", {"alternative": "greater"}, {"alternative": "two-sided"}),
    ("by", {"by": "country"}, {"by": None}),
    ("trend", {"trend": "daily"}, {"trend": None}),
    ("sequential", LOOKS, {"sequential": None}),
    ("design", {"design": incr.Encouragement(uptake="clicked")}, {"design": incr.Randomized()}),
    ("design", {"design": incr.Observational(adjust=["age"])}, {"design": incr.Randomized()}),
]


@pytest.mark.parametrize(("field", "given", "instead"), REFUSED, ids=[row[0] for row in REFUSED])
def test_what_no_quantile_can_be_read_with_is_refused_when_declared(field, given, instead):
    with pytest.raises(incr.Unsupported) as raised:
        incr.Spec(metrics=[SPEND, MEDIAN], **given)
    assert (raised.value.code, raised.value.field) == ("unsupported", field)
    first, second = raised.value.route.split(" or ")
    assert f"{field}=" in first and "without incr.quantile" in second
    incr.Spec(metrics=[SPEND, MEDIAN], **given | instead)
    incr.Spec(metrics=[SPEND], **given)


def test_what_is_not_built_yet_says_so_and_its_way_round_works():
    """One call per segment, or per day on the rows up to it, reads those units alone."""
    a, b = waits(80), waits(80, 2)
    days = table(a, b).with_row_index("user").with_columns(first=pl.lit(1))
    days = pl.concat([days.with_columns(day=pl.lit(date(2025, 1, d))) for d in (1, 2)])
    days = days.with_columns(since=pl.lit(date(2025, 1, 1)))
    columns = {"unit": "user", "date": "day", "exposed": "since"}
    for option, given in (("by", {"by": "first"}), ("trend", {"trend": "daily", **columns})):
        with pytest.raises(incr.Unsupported) as raised:
            analyze(days, **given)
        assert f"without {option}=" in raised.value.route
    first = analyze(days.filter(pl.col("day") == date(2025, 1, 1)), **columns).rows[0]
    assert first == analyze(table(a, b)).rows[0]


def test_sums_hold_no_quantile():
    data = table(SIX, SIX)
    with pytest.raises(incr.Unsupported) as raised:
        analyze(incr.summarize(data, metrics=[SPEND], arm="arm", control="a"), MEDIAN)
    assert raised.value.route
    with pytest.raises(incr.Unsupported):
        incr.Baseline.from_data(
            incr.summarize(data, metrics=[SPEND], arm="arm", control="a"), MEDIAN
        )


# Sizing

PILOT = pl.DataFrame({"y": waits(2000), "rounded": np.round(waits(2000), 1).tolist()})


def pilot(column="y", q=0.5, units=None):
    data = PILOT if units is None else pl.DataFrame({"y": waits(units)})
    return incr.Baseline.from_data(data, incr.quantile(column, q, name="median"))


@pytest.mark.parametrize("column", ["y", "rounded"])
@pytest.mark.parametrize("q", [0.5, 0.9])
def test_a_plan_at_the_pilots_size_has_the_error_of_a_readout_there(column, q):
    values = PILOT[column].to_list()
    row = analyze(table(values, values), incr.quantile("y", q)).rows[0]
    plan = incr.power(pilot(column, q), lift=0.05, n_control=2000)
    away = math.log(1.05) / row.se
    assert plan.power == pytest.approx(stats.norm.cdf(away - Z) + stats.norm.cdf(-away - Z))


def test_a_guards_plan_at_the_pilots_size_has_the_error_of_its_readout():
    values = PILOT["rounded"].to_list()
    row = analyze(table(values, values), incr.quantile("y", 0.9, **GUARD)).rows[0]
    spec = incr.Spec(metrics=[incr.quantile("rounded", 0.9, **GUARD)])
    plan = incr.power(pilot("rounded", 0.9), spec, n_control=2000)
    away = math.log(1.05) / row.se  # no change lies 5% from the margin
    assert plan.power == pytest.approx(stats.norm.cdf(away - stats.norm.isf(0.05)))


def test_a_guard_is_sized_to_pass_when_nothing_changes():
    guard = incr.Spec(metrics=[incr.quantile("y", 0.5, **GUARD)])
    plan = incr.sample_size(pilot(), guard)
    assert (plan.lift, plan.margin_lift, plan.alternative) == (0.0, 0.05, "less")
    assert 0.8 <= plan.power < 0.82
    sizes = {"n_control": plan.n_control, "n_treatment": plan.n_treatment}
    assert incr.power(pilot(), guard, **sizes).power == plan.power
    least = incr.mde(pilot(), guard, **sizes)
    assert 0.0 <= least.lift < 0.001 and least.power == pytest.approx(0.8)


@pytest.mark.parametrize("column", ["y", "rounded"])
def test_a_size_has_its_power_and_its_effect_is_the_smallest_found(column):
    shares = {"control": 0.4, "treatment": 0.6}
    plan = incr.sample_size(pilot(column), lift=0.05, allocation=shares)
    assert 0.8 <= plan.power < 0.82
    assert plan.n_control == math.ceil(plan.n_treatment * 0.4 / 0.6)
    sizes = {"n_control": plan.n_control, "n_treatment": plan.n_treatment}
    assert incr.power(pilot(column), lift=0.05, **sizes).power == plan.power
    least = incr.mde(pilot(column), **sizes)
    assert 0.049 < least.lift <= 0.05 and least.power == pytest.approx(0.8)
    more = incr.sample_size(pilot(column), lift=0.025, allocation=shares)
    assert more.n_treatment > 3 * plan.n_treatment


def test_the_search_for_a_size_does_not_pass_over_a_smaller_one_nearby():
    """Ranks are whole numbers, so 114 units an arm will do and 115 to 118 will not."""
    few = [6.99, 7.99, 8.99, 9.99, 10.99, 10.99, 11.99, 12.99, 13.99, 13.99, 14.99, 17.99, 18.99]
    base = incr.Baseline.from_data(pl.DataFrame({"y": few}), incr.quantile("y", 0.5))
    assert incr.sample_size(base, lift=0.3).n_treatment == 114
    powers = [incr.power(base, lift=0.3, n_control=n).power for n in range(113, 120)]
    assert [power >= 0.8 for power in powers] == [False, True, *[False] * 4, True]


def test_a_size_says_when_the_noise_of_the_lift_set_it():
    """A sixfold median is found by fewer units than give a lift the analysis reports."""
    noisy = pl.DataFrame({"y": np.random.default_rng(0).lognormal(0.0, 2.0, 1000)})
    base = incr.Baseline.from_data(noisy, incr.quantile("y", 0.5))
    by_noise = incr.sample_size(base, lift=5.0)
    assert by_noise.set_by == "error" and "set_by='error'" in repr(by_noise)
    fewer = incr.power(base, lift=5.0, n_control=by_noise.n_control - 1)
    assert fewer.power >= 0.8 and fewer.set_by is None
    assert incr.sample_size(base, lift=0.5).set_by is None


def test_a_plan_says_how_many_units_it_rests_on_and_when_they_are_few():
    """A median of 100 units lies between ranks 40 and 61: 21 gaps, so 10.5 degrees of freedom."""
    plans = [incr.sample_size(pilot(units=n), lift=0.1) for n in (100, 20_000)]
    assert [plan.pilot_units for plan in plans] == [100, 20_000]
    (note,), none = (plan.notes for plan in plans)
    want = [10.5 / stats.chi2.isf(p, 10.5) for p in (0.1, 0.9)]
    assert note.code == "small_pilot" and not none
    assert [note.details["least"], note.details["most"]] == pytest.approx(want, rel=1e-9)


def test_units_without_a_value_are_planned_for():
    """Half the units have none, so twice as many are assigned for the same number analysed."""
    skip = incr.quantile("y", 0.5, missing="skip")
    holes = pl.DataFrame({"y": [x for one in waits(400) for x in (one, None)]})
    whole = incr.sample_size(
        incr.Baseline.from_data(pl.DataFrame({"y": waits(400)}), skip), lift=0.1
    )
    found = incr.sample_size(incr.Baseline.from_data(holes, skip), lift=0.1)
    assert found.pilot_units == whole.pilot_units == 400
    assert found.eligible_control == whole.n_control
    assert found.n_control == pytest.approx(2 * whole.n_control, abs=2)


def test_a_baseline_is_control_alone_and_a_role_sets_the_level():
    data = table(waits(500), waits(500, 2, scale=3))
    two = [incr.quantile("y", 0.5, role="primary"), incr.mean("spend", role="primary")]
    base = incr.Baseline.from_data(data, two[0], arm="arm", control="a")
    alone = incr.Baseline.from_data(data.head(500), two[0])
    assert incr.sample_size(base, lift=0.1) == incr.sample_size(alone, lift=0.1)
    planned = incr.sample_size(base, incr.Spec(metrics=two), metric="y", lift=0.1)
    assert planned == incr.sample_size(base, lift=0.1, alpha=0.025)


COARSE = pl.DataFrame({"y": [1.0, 2.0, 3.0] * 50})
UNPLANNED = [
    ("unsupported", "alternative", lambda: incr.sample_size(pilot(), lift=1, alternative="less")),
    ("unsupported", "diff", lambda: incr.sample_size(pilot(), diff=2.0)),
    ("conflicting_option", "lift", lambda: incr.sample_size(pilot(), lift=0.0)),
    (
        *("conflicting_option", "lift"),  # beyond the margin: no size shows it no worse
        lambda: incr.sample_size(
            pilot(), incr.Spec(metrics=[incr.quantile("y", 0.5, **GUARD)]), lift=0.06
        ),
    ),
    ("out_of_range", "n_control", lambda: incr.power(pilot(), lift=0.1, n_control=19)),
    ("out_of_range", "n_control", lambda: incr.power(pilot(q=0.9), lift=0.1, n_control=35)),
    ("out_of_range", "power", lambda: incr.mde(pilot(), n_control=20, power=0.02)),
    (
        *("conflicting_option", "baseline"),
        lambda: incr.power(
            pilot(), incr.Spec(metrics=[incr.quantile("y", 0.9)]), lift=1, n_control=99
        ),
    ),
    (
        *("conflicting_option", "baseline"),
        lambda: incr.power(
            incr.Baseline.mean(1, 1), incr.Spec(metrics=[MEDIAN]), lift=1, n_control=99
        ),
    ),
    ("out_of_range", "data", lambda: incr.Baseline.from_data(PILOT.head(5), MEDIAN)),
    ("out_of_range", "data", lambda: incr.Baseline.from_data(PILOT * 0.0, MEDIAN)),
    (
        *("out_of_range", "lift"),  # recorded in thirds, so no size finds a tenth
        lambda: incr.sample_size(incr.Baseline.from_data(COARSE, MEDIAN), lift=0.1),
    ),
]


@pytest.mark.parametrize("typed", [incr.Baseline.mean(1, 1), incr.Baseline.conversion(0.1)])
def test_a_typed_baseline_of_another_kind_is_sent_to_the_data(typed):
    with pytest.raises(incr.InvalidArgument) as raised:
        incr.sample_size(typed, incr.Spec(metrics=[MEDIAN]), lift=0.1)
    assert "from_data" in raised.value.route


@pytest.mark.parametrize(("code", "field", "ask"), UNPLANNED)
def test_what_cannot_be_sized_is_refused(code, field, ask):
    with pytest.raises(incr.IncrementError) as raised:
        ask()
    assert (raised.value.code, raised.value.field) == (code, field) and raised.value.route


def test_mde_of_a_lower_is_better_quantile_guardrail_searches_past_mean_peak():
    guard = incr.quantile("y", 0.9, role="guardrail", better="lower", margin_lift=0.05)
    spec = incr.Spec(metrics=[guard])
    wide = pl.DataFrame({"y": np.exp(np.random.default_rng(0).normal(0, 1.5, 2000))})
    base = incr.Baseline.from_data(wide, guard)
    found = incr.mde(base, spec, n_control=50)
    assert found.lift < -0.66
    assert incr.power(base, spec, lift=found.lift, n_control=50).power == pytest.approx(
        0.8, abs=1e-3
    )
