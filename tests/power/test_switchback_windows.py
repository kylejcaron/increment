"""Per-window coin-flip planning: closed form, refusals, and runtime agreement."""

import math
from collections.abc import Iterator
from fractions import Fraction
from itertools import combinations, product
from statistics import mean, variance

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import nct, norm, t

from increment._unit_cycle import window_admission_rule
from increment.compatibility import _primary_arm_level
from increment.errors import CodedError, InvalidRequestError
from increment.estimation.contrast import WindowArmComparisons
from increment.estimation.decision_types import ContrastDecisionProcedure
from increment.estimation.switchback_windows import (
    series_moments,
    window_arm_spread,
    window_control_moments,
    window_difference,
    window_ratio,
)
from increment.power import (
    switchback_achieved_power,
    switchback_minimum_detectable_effect,
    switchback_required_blocks_or_units,
)
from increment.power._switchback_guards import _ROUTES
from increment.power.core import _pilot_variance_bound
from increment.power.switchback import SwitchbackBaseline
from increment.power.switchback_profiles import (
    SwitchbackConversionBaseline,
    SwitchbackTrajectoryBaseline,
)
from increment.power.switchback_schedule import switchback_schedule_refusal_probability
from increment.power.switchback_windows import (
    SwitchbackWindowBaseline,
    SwitchbackWindowPowerResult,
    _closed_form_variance,
    switchback_window_minimum_detectable_effect,
    switchback_window_power,
    switchback_window_required_size,
)
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.semantics.models import AnalysisPlan
from tests.estimation.test_contrast import _make_window_stats
from tests.test_switchback_window_frame import A6, B6, A, B, _window_pilot_baseline


def _assignment(p, independence_unit):
    return SwitchbackAssignment(
        sequence=BernoulliWindowOrder(probability_treated=p, independence_unit=independence_unit),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )


def _baseline(
    p,
    T,
    sd=2.0,
    *,
    sd_treated=None,
    sd_control=None,
    metric="orders",
    independence="unit_cycle",
    mean_control=None,
):
    control = sd if sd_control is None else sd_control
    shared = independence == "shared_block"
    return SwitchbackWindowBaseline(
        assignment=_assignment(p, independence),
        metric=metric,
        control_group="control",
        treatment_group="treatment",
        windows_per_unit=None if shared else T,
        sd_control=control,
        sd_treated=control if sd_treated is None else sd_treated,
        mean_control=mean_control,
    )


# One primary, orders: per arm it compiles to _procedure() split across the treated arms.
_PLAN = AnalysisPlan(primary=("orders",))


def _procedure(alpha=0.05, forecast_column=None, metric="orders", alternative="two-sided"):
    return ContrastDecisionProcedure(
        metric=metric,
        role="primary",
        alternative=alternative,
        null_abs=0.0,
        alpha=alpha,
        forecast_column=forecast_column,
    )


def _patterns(units: int, windows: int) -> Iterator[tuple[bool, ...]]:
    yield from product((False, True), repeat=units * windows)


def _pattern_probability(pattern, p):
    treated = sum(pattern)
    return p**treated * (1 - p) ** (len(pattern) - treated)


def _admits_at_runtime(pattern, windows: int, p: float) -> bool:
    # A schedule is kept when some unit holds an admissible treated count; refusal needs every unit out.
    rule = window_admission_rule(windows, p)
    units = len(pattern) // windows
    return any(rule.admits(sum(pattern[u * windows : (u + 1) * windows])) for u in range(units))


def test_closed_form_power_four_units():
    r = switchback_window_power(4, 1.0, _baseline(p=0.5, T=48, sd=2.0), _procedure(alpha=0.05))
    assert r.standard_error == pytest.approx(math.sqrt(1 / 12))
    assert r.df == pytest.approx(184.0)
    admission = 1 - (2 * 49 / 2**48) ** 4  # B = 1 - (1 - A)^4 with 1 - A = 2 * 49 / 2^48
    assert r.power == pytest.approx(
        norm.cdf(1 / math.sqrt(1 / 12) - t.isf(0.025, 184)) * admission, rel=1e-12
    )


@pytest.mark.parametrize(
    ("independence", "n", "T", "expected"),
    [
        ("unit_cycle", 2, 4, 25 / 64),  # T=4, p=.5: A = 6/16; refused = (1 - A)^2 = 25/64
        ("unit_cycle", 1, 4, 0.625),  # one store: 1 - C(4,2)/16
        ("shared_block", 4, 1, 0.625),
    ],
)
def test_window_refusal_probability(independence, n, T, expected):
    assert switchback_schedule_refusal_probability(
        _assignment(0.5, independence), n, cycles_per_unit=T
    ) == pytest.approx(expected)


def test_refusal_probability_many_short_window_units():
    # T=14, p=.5: a unit is left out when Bin(14,.5) is in {0,1,13,14}: 15/8192.
    # Refusal needs every unit left out: (15/8192)^20, representable where 500 units underflow.
    assert switchback_schedule_refusal_probability(
        _assignment(0.5, "unit_cycle"), 20, cycles_per_unit=14
    ) == pytest.approx((15 / 8192) ** 20, rel=1e-12)


@pytest.mark.parametrize(
    ("units", "windows", "expected"),
    [(2, 4, 0.98507008), (2, 5, 0.89383168), (1, 7, 0.72784)],
)
def test_design_refusal_over_arms_matches_enumeration(units, windows, expected):
    # Exact enumeration of the 3**windows label patterns per unit, arms B and C at 0.3 and the
    # leftover 0.4 as control: the design refuses when some arm's pair fails in every unit.
    assert switchback_schedule_refusal_probability(
        _assignment({"B": 0.3, "C": 0.3}, "unit_cycle"), units, cycles_per_unit=windows
    ) == pytest.approx(expected, rel=1e-8)


def test_named_arm_refusal_is_its_pair_against_control():
    # Arm B at 0.3 against control at 0.4; the third arm C counts toward neither side.
    assert switchback_schedule_refusal_probability(
        _assignment({"B": 0.3, "C": 0.3}, "unit_cycle"), 1, cycles_per_unit=7, arm="B"
    ) == pytest.approx(0.4720096, rel=1e-9)


def test_unknown_arm_is_a_registered_refusal():
    with pytest.raises(CodedError) as caught:
        switchback_schedule_refusal_probability(
            _assignment({"B": 0.3, "C": 0.3}, "unit_cycle"), 1, cycles_per_unit=7, arm="Z"
        )
    assert (caught.value.code, caught.value.context["field"]) == (
        "power.switchback.baseline",
        "arm",
    )


def _enumerated_refused_arm_sets(windows, arm_probabilities, control):
    # Exhaustive law of the arms whose pair refuses one unit's series. Label 0 is control;
    # labels 1.. are the arms in mapping order.
    weights = (control, *arm_probabilities.values())
    law: dict[frozenset[int], float] = {}
    for pattern in product(range(len(weights)), repeat=windows):
        counts = [pattern.count(label) for label in range(len(weights))]
        refused = frozenset(
            arm for arm in range(1, len(weights)) if counts[0] <= 1 or counts[arm] <= 1
        )
        law[refused] = law.get(refused, 0.0) + math.prod(weights[label] for label in pattern)
    return law


def _enumerated_design_refusal(windows, units, arm_probabilities, control):
    # Some arm keeps no series when, in every unit, its pair refuses.
    law = _enumerated_refused_arm_sets(windows, arm_probabilities, control)
    total = 0.0
    for combo in product(law.items(), repeat=units):
        if frozenset.intersection(*(refused for refused, _ in combo)):
            total += math.prod(mass for _, mass in combo)
    return total


@pytest.mark.parametrize(
    ("units", "arms"),
    [
        (1, {"B": 0.1, "C": 0.15, "D": 0.2, "E": 0.1, "F": 0.2}),
        (2, {"B": 0.1, "C": 0.15, "D": 0.2, "E": 0.1, "F": 0.2}),
        (1, {f"A{i}": 0.05 for i in range(10)}),
    ],
)
def test_design_refusal_over_five_and_ten_arms_matches_enumeration(units, arms):
    windows = 4
    control = 1 - math.fsum(arms.values())
    assert switchback_schedule_refusal_probability(
        _assignment(arms, "unit_cycle"), units, cycles_per_unit=windows
    ) == pytest.approx(_enumerated_design_refusal(windows, units, arms, control), rel=1e-9)


def test_design_refusal_over_ten_arms_is_refused_with_bounds():
    # The exact design refusal costs about 3**arms terms, so past ten arms it refuses with
    # bounds: the largest arm refusal to the power of the series, and their capped sum.
    arms = {f"A{i}": 0.05 for i in range(11)}
    windows, units = 4, 2
    control = 1 - math.fsum(arms.values())
    law = _enumerated_refused_arm_sets(windows, arms, control)
    per_arm = [
        sum(mass for refused, mass in law.items() if arm in refused) ** units
        for arm in range(1, len(arms) + 1)
    ]
    with pytest.raises(CodedError) as caught:
        switchback_schedule_refusal_probability(
            _assignment(arms, "unit_cycle"), units, cycles_per_unit=windows
        )
    context = caught.value.context
    assert (caught.value.code, context["reason"], context["field"]) == (
        "power.switchback.n",
        "design_refusal_too_costly",
        "probability_treated",
    )
    assert context["lower"] == pytest.approx(max(per_arm), rel=1e-9)
    assert context["upper"] == pytest.approx(min(1.0, math.fsum(per_arm)), rel=1e-9)


def test_one_arm_mapping_design_refusal_is_the_two_arm_refusal():
    # p = 1/2 with T = 4: A = 6/16 and the unit is refused with 1 - A; two units square it.
    assert switchback_schedule_refusal_probability(
        _assignment({"B": 0.5}, "unit_cycle"), 2, cycles_per_unit=4
    ) == pytest.approx(25 / 64, rel=1e-12)


def test_shared_window_refusal_probability_needs_one_cycle_per_unit():
    with pytest.raises(CodedError) as caught:
        switchback_schedule_refusal_probability(
            _assignment(0.5, "shared_block"), 4, cycles_per_unit=2
        )
    assert (caught.value.code, caught.value.context["field"]) == (
        "power.switchback.n",
        "cycles_per_unit",
    )


@pytest.mark.parametrize(
    ("p", "available", "df"),
    [
        (0.5, True, 2.0),  # pT = (1-p)T = 2: a = b = sigma^2/2, df = (2a)^2 / (a^2 + a^2) = 2
        (0.75, False, None),  # (1-p)T = 1 < 2: the df denominator term (1-p)T - 1 is 0
        (0.8, False, None),  # (1-p)T = 0.8 < 2: that term is -0.2
    ],
)
def test_expected_window_bound_at_four_windows(p, available, df):
    r = switchback_window_power(1, 1.0, _baseline(p=p, T=4, sd=2.0), _procedure())
    assert r.admission_probability == pytest.approx(6 * p**2 * (1 - p) ** 2)
    if available:
        assert r.df == pytest.approx(df) and r.power is not None
    else:
        assert (r.power, r.standard_error, r.df) == (None, None, None)
        assert {
            r.power_unavailable_reason,
            r.standard_error_unavailable_reason,
            r.df_unavailable_reason,
        } == {"insufficient_expected_windows"}


def test_shared_grain_below_the_expected_window_bound_is_unavailable():
    r = switchback_window_power(
        4, 1.0, _baseline(p=0.75, T=None, sd=2.0, independence="shared_block"), _procedure()
    )
    assert (r.power, r.power_unavailable_reason) == (None, "insufficient_expected_windows")


def test_one_store_and_shared_48_windows_plan_the_same_series():
    unit = switchback_window_power(1, 1.0, _baseline(p=0.5, T=48, sd=2.0), _procedure())
    shared = switchback_window_power(
        48, 1.0, _baseline(p=0.5, T=None, sd=2.0, independence="shared_block"), _procedure()
    )
    for r in (unit, shared):
        assert r.standard_error == pytest.approx(math.sqrt(1 / 3))
        assert r.df == pytest.approx(46.0)


def test_forecast_adjusted_procedure_refuses_in_planner():
    with pytest.raises(CodedError) as caught:
        switchback_window_power(
            4, 1.0, _baseline(p=0.5, T=48, sd=2.0), _procedure(forecast_column="forecast")
        )
    assert caught.value.code == "power.switchback.plan"


def test_planner_variance_matches_runtime_at_matched_inputs():
    # 4 units, T=8, p=.75: 6 treated windows with sample variance 9 and 2 control windows
    # with sample variance 2. Hand: a = 9/6 = 3/2, b = 2/2 = 1, V = (a+b)/4 = 5/8,
    # df = 4(a+b)^2/(a^2/5 + b^2/1) = 500/29.
    unit = series_moments(
        (True,) * 6 + (False,) * 2,
        (Fraction(29, 2), Fraction(11, 2), Fraction(23, 2), Fraction(17, 2), 10, 10, 9, 11),
    )
    runtime = window_difference((unit,) * 4)
    closed_variance, closed_df = _closed_form_variance(
        4, _baseline(p=0.75, T=8, sd_treated=3.0, sd_control=math.sqrt(2))
    )
    assert (runtime.se, runtime.dof) == pytest.approx((math.sqrt(5 / 8), 500 / 29), rel=1e-12)
    assert (runtime.se, runtime.dof) == pytest.approx(
        (math.sqrt(closed_variance), closed_df), rel=1e-12
    )


def test_planner_ratio_variance_matches_runtime_at_matched_inputs():
    # Unit denominators of 1 make each linearized contribution the outcome minus its arm
    # mean, so the ratio reduces to the difference.
    unit = series_moments(
        (True,) * 6 + (False,) * 2,
        (Fraction(29, 2), Fraction(11, 2), Fraction(23, 2), Fraction(17, 2), 10, 10, 9, 11),
        (1,) * 8,
    )
    runtime = window_ratio((unit,) * 4, alpha=0.05)
    closed_variance, closed_df = _closed_form_variance(
        4,
        _baseline(
            p=0.75,
            T=8,
            sd_treated=3.0,
            sd_control=math.sqrt(2),
            metric="orders_per_session",
        ),
    )
    assert (runtime.se, runtime.dof) == pytest.approx(
        (math.sqrt(closed_variance), closed_df), rel=1e-12
    )
    assert (runtime.se, runtime.dof) == pytest.approx((math.sqrt(5 / 8), 500 / 29), rel=1e-12)


def test_ratio_pilot_reproduces_the_runtime_standard_error_across_unit_levels():
    # Two small and two large units, whose ratios and denominator levels both differ.
    flags = (True,) * 6 + (False,) * 2
    small = (flags, (5, 9, 4, 8, 6, 7, 3, 5), (2, 3, 2, 3, 2, 3, 2, 3))
    large = (flags, (90, 99, 84, 96, 93, 90, 61, 70), (20, 22, 19, 23, 21, 21, 20, 22))
    units = (small, small, large, large)
    runtime = window_ratio([series_moments(*unit) for unit in units], alpha=0.05)
    pilot = SwitchbackWindowBaseline.from_pilot(
        _make_window_stats(*units, aggregation="ratio", treatment_probability=0.75),
        _assignment(0.75, "unit_cycle"),
    )
    assert isinstance(pilot.sd_treated, float) and isinstance(pilot.sd_control, float)
    # The 80% bound multiplies each arm's pooled variance: 4·5 treated and 4·1 control df.
    unbounded = pilot.model_copy(
        update={
            "sd_treated": pilot.sd_treated / math.sqrt(_pilot_variance_bound(1.0, 20)),
            "sd_control": pilot.sd_control / math.sqrt(_pilot_variance_bound(1.0, 4)),
        }
    )
    planned_variance, _ = _closed_form_variance(4, unbounded)
    assert runtime.se == pytest.approx(math.sqrt(planned_variance), rel=1e-12)


# Task 6's asymmetric matched case: 6 treated and 2 control windows per unit.
MATCHED = ((True,) * 6 + (False,) * 2, (14.5, 5.5, 11.5, 8.5, 10, 10, 9, 11))


def test_pilot_baseline_pools_within_unit_window_spread():
    baseline = _window_pilot_baseline(units={"a": A6, "b": B6}, independence_unit="unit_cycle")
    assert isinstance(baseline, SwitchbackWindowBaseline)
    assert baseline.windows_per_unit == 6
    # Pooled spreads 10/3 (df 3) and 4/5 (df 5), each at its 80% upper bound.
    assert (baseline.sd_treated, baseline.sd_control) == pytest.approx(
        (
            math.sqrt(_pilot_variance_bound(10 / 3, 3)),
            math.sqrt(_pilot_variance_bound(4 / 5, 5)),
        ),
        rel=1e-12,
    )


def test_pilot_baseline_is_on_the_roster_mean_scale_at_shared_grain():
    baseline = _window_pilot_baseline(units={"a": A6, "a2": A6}, independence_unit="shared_block")
    assert baseline.windows_per_unit is None
    # The roster mean is one series (A6): df 1 treated, df 3 control.
    assert (baseline.sd_treated, baseline.sd_control) == pytest.approx(
        (
            math.sqrt(_pilot_variance_bound(2.0, 1)),
            math.sqrt(_pilot_variance_bound(2 / 3, 3)),
        ),
        rel=1e-12,
    )


@pytest.mark.parametrize("ratio", [False, True])
def test_pilot_spread_is_the_runtime_spread_before_the_bound(ratio):
    # Four identical units; ratio contributions use unit denominators of 1.
    outcomes = [Fraction(x) for x in MATCHED[1]]
    unit = series_moments(MATCHED[0], outcomes, (1,) * 8 if ratio else None)
    assert window_arm_spread((unit,) * 4, ratio=ratio) == ((6, 9, 2, 2),) * 4


def test_pilot_baseline_applies_the_80_percent_bound_to_the_matched_spread():
    baseline = _window_pilot_baseline(
        units=dict.fromkeys("abcd", MATCHED), independence_unit="unit_cycle"
    )
    # Pooled df: treated 4 * 5 = 20, control 4 * 1 = 4.
    assert (baseline.sd_treated, baseline.sd_control) == pytest.approx(
        (
            math.sqrt(_pilot_variance_bound(9.0, 20)),
            math.sqrt(_pilot_variance_bound(2.0, 4)),
        ),
        rel=1e-12,
    )


def test_sd_treated_defaults_to_sd_control():
    baseline = SwitchbackWindowBaseline(
        assignment=_assignment(0.5, "unit_cycle"),
        metric="orders",
        control_group="control",
        treatment_group="treatment",
        windows_per_unit=48,
        sd_control=2.0,
    )
    assert baseline.sd_treated == 2.0
    restored = SwitchbackWindowBaseline.model_validate_json(baseline.model_dump_json())
    assert restored.sd_treated == 2.0


def test_pilot_baseline_refuses_a_forecast_adjusted_metric():
    with pytest.raises(CodedError) as caught:
        _window_pilot_baseline(
            units={"a": B6, "b": B6}, independence_unit="unit_cycle", metric="orders_adj"
        )
    assert caught.value.code == "power.switchback.baseline"


@pytest.mark.parametrize(
    "scale",
    [
        # The spread itself overflows.
        1e160,
        # The spread stays finite, but its 80% bound overflows.
        4e153,
    ],
)
def test_pilot_baseline_refuses_a_spread_beyond_the_float_range(scale):
    huge = (MATCHED[0], tuple(x * scale for x in MATCHED[1]))
    with pytest.raises(CodedError) as caught:
        _window_pilot_baseline(units=dict.fromkeys("abcd", huge), independence_unit="unit_cycle")
    assert caught.value.code == "power.switchback.baseline"


@given(
    st.integers(4, 7).flatmap(lambda w: st.tuples(st.just(w), st.integers(1, 12 // w))),
    st.sampled_from([0.5, 0.8]),
)
def test_runtime_admission_matches_planned_refusal_mass(windows_units, p):
    # windows * units <= 12, so one example enumerates at most 2**12 patterns.
    windows, units = windows_units
    admitted_mass = sum(
        _pattern_probability(pattern, p)
        for pattern in _patterns(units, windows)
        if _admits_at_runtime(pattern, windows, p)
    )
    refusal = switchback_schedule_refusal_probability(
        _assignment(p, "unit_cycle"), units, cycles_per_unit=windows
    )
    assert admitted_mass == pytest.approx(1 - refusal, rel=1e-12)


def _call_existing_planner_with_window_law(entry):
    assignment = _assignment(0.5, "unit_cycle")
    if entry == "switchback_baseline":
        return SwitchbackBaseline(
            assignment=assignment,
            metric="orders",
            control_group="control",
            treatment_group="treatment",
            aggregation="sum",
            estimand="retained_window_total_difference",
            delta_ref=0.0,
            sd_a=1.0,
            sd_g=0.0,
            rho=0.0,
        )
    pilot = {
        "assignment": assignment,
        "metric": "orders",
        "control_group": "control",
        "treatment_group": "treatment",
        "roster": ["a", "b"],
        "observed": np.array([[5], [7]]),
        "treated": np.array([[True], [False]]),
        "delta_ref": 0.0,
    }
    if entry == "profile_pilot":
        return SwitchbackTrajectoryBaseline.from_pilot(**pilot)
    return SwitchbackConversionBaseline.from_pilot(**pilot)


@pytest.mark.parametrize("entry", ["switchback_baseline", "profile_pilot", "conversion_pilot"])
def test_existing_planners_refuse_the_window_law(entry):
    with pytest.raises(CodedError) as caught:
        _call_existing_planner_with_window_law(entry)
    assert caught.value.code == "power.switchback.baseline"
    assert caught.value.context["field"] == "assignment.sequence.scheme"
    assert caught.value.context["value"] == "bernoulli_window"


@pytest.mark.parametrize(
    ("windows", "exact"),
    [(48, Fraction(98, 2**48)), (59, Fraction(120, 2**59))],
)
def test_unit_refusal_matches_the_exact_tail(windows, exact):
    # At p = 1/2 the refused tail is P(Bin <= 1) + P(Bin >= windows - 1) = 2(windows + 1) / 2**windows.
    refusal = switchback_schedule_refusal_probability(
        _assignment(0.5, "unit_cycle"), 1, cycles_per_unit=windows
    )
    assert refusal == pytest.approx(float(exact), rel=1e-12, abs=0.0)


def test_tiny_unit_refusal_keeps_log_precision():
    refusal = switchback_schedule_refusal_probability(
        _assignment(0.5, "unit_cycle"), 1, cycles_per_unit=100
    )
    assert math.log(refusal) == pytest.approx(math.log(float(Fraction(202, 2**100))), abs=1e-12)


def test_window_law_at_59_windows_is_a_valid_probability_for_one_store_and_shared():
    exact_refusal = float(Fraction(120, 2**59))
    shared_result = switchback_window_power(
        59, 1.0, _baseline(0.5, None, independence="shared_block"), _procedure()
    )
    single_store_result = switchback_window_power(1, 1.0, _baseline(0.5, 59), _procedure())
    assert shared_result.admission_probability is not None
    assert single_store_result.admission_probability is not None
    assert 0.0 <= shared_result.admission_probability <= 1.0
    assert 0.0 <= single_store_result.admission_probability <= 1.0
    refusal = switchback_schedule_refusal_probability(
        _assignment(0.5, "shared_block"), 59, cycles_per_unit=1
    )
    assert refusal == pytest.approx(exact_refusal, rel=1e-12, abs=0.0)


def test_admission_that_underflows_to_zero_is_refused():
    with pytest.raises(CodedError) as caught:
        switchback_window_power(2, 1.0, _baseline(1e-200, 4), _procedure())
    assert caught.value.code == "power.switchback.n"
    assert caught.value.context["field"] == "probability_treated"
    assert caught.value.context["route"] != _ROUTES["n"]


@pytest.mark.parametrize("field", ["forecast_column", "reference"])
def test_adjusted_procedure_refusals_route_to_the_unadjusted_metric(field):
    procedure = (
        _procedure(forecast_column="forecast")
        if field == "forecast_column"
        else _procedure().model_copy(update={"reference": "unit-cycle reference"})
    )
    with pytest.raises(CodedError) as caught:
        switchback_window_power(4, 1.0, _baseline(0.5, 48), procedure)
    assert caught.value.context["field"] == field
    assert caught.value.context["route"] == "Plan the unadjusted metric."


def test_window_result_names_a_null_without_its_reason():
    with pytest.raises(InvalidRequestError) as caught:
        SwitchbackWindowPowerResult(
            baseline=_baseline(0.5, 48),
            procedure=_procedure(),
            n=4,
            delta=1.0,
            df=10.0,
            standard_error=0.5,
            power=None,
            admission_probability=0.5,
        )
    assert caught.value.context["field"] == "power"


def test_admission_probability_at_huge_window_count_is_exact():
    # Refused mass at p = 1/2 is 2(T+1)/2**T, far below float resolution, so admission is 1.
    assert window_admission_rule(2**40, 0.5).probability == 1.0


def test_zero_window_variance_is_unavailable():
    result = switchback_window_power(4, 1.0, _baseline(0.5, 8, sd_control=0.0), _procedure())
    assert result.power is None
    assert result.power_unavailable_reason == "degenerate_zero_variance"
    assert result.standard_error is None


@pytest.mark.parametrize("delta", [math.nan, math.inf])
def test_nonfinite_window_delta_is_refused(delta):
    with pytest.raises(CodedError) as caught:
        switchback_window_power(4, delta, _baseline(0.5, 8), _procedure())
    assert caught.value.code == "power.switchback.delta"


def test_forecast_adjusted_procedure_names_its_field():
    with pytest.raises(CodedError) as caught:
        switchback_window_power(4, 1.0, _baseline(0.5, 8), _procedure(forecast_column="forecast"))
    assert caught.value.code == "power.switchback.plan"
    assert caught.value.context["field"] == "forecast_column"


def test_mismatched_metric_names_its_field():
    with pytest.raises(CodedError) as caught:
        switchback_window_power(4, 1.0, _baseline(0.5, 8), _procedure(metric="revenue"))
    assert caught.value.code == "power.switchback.plan"
    assert caught.value.context["field"] == "metric"


@pytest.mark.parametrize("alternative", ["two-sided", "greater"])
def test_unit_grain_needs_at_least_one_unit(alternative):
    with pytest.raises(CodedError) as caught:
        switchback_window_power(0, 1.0, _baseline(0.5, 8), _procedure(alternative=alternative))
    assert caught.value.code == "power.switchback.n"
    assert caught.value.context["field"] == "n"


@pytest.mark.parametrize("alternative", ["two-sided", "greater"])
def test_shared_grain_needs_at_least_four_windows(alternative):
    with pytest.raises(CodedError) as caught:
        switchback_window_power(
            3,
            1.0,
            _baseline(0.5, None, independence="shared_block"),
            _procedure(alternative=alternative),
        )
    assert caught.value.code == "power.switchback.n"


def test_unit_cycle_needs_at_least_four_windows_per_unit():
    with pytest.raises(CodedError) as caught:
        switchback_schedule_refusal_probability(
            _assignment(0.5, "unit_cycle"), 2, cycles_per_unit=3
        )
    assert caught.value.code == "power.switchback.n"
    assert caught.value.context["field"] == "cycles_per_unit"


def test_one_sided_power_uses_the_favorable_tail():
    # Closed form at p = 1/2, sd = 2, windows = 48, four units: variance 1/12, df 184.
    result = switchback_window_power(4, 1.0, _baseline(0.5, 48), _procedure(alternative="greater"))
    expected = norm.cdf(1.0 / math.sqrt(1 / 12) - t.isf(0.05, 184))
    assert result.power == pytest.approx(expected * result.admission_probability, rel=1e-12)


def _call_window_solver(solver, baseline, procedure):
    if solver == "minimum_detectable_effect":
        return switchback_window_minimum_detectable_effect(4, baseline, procedure, target_power=0.8)
    return switchback_window_required_size(1.0, baseline, procedure, target_power=0.8)


def test_mde_four_units_is_the_closed_form():
    r = switchback_window_minimum_detectable_effect(
        4, _baseline(0.5, 48), _procedure(alpha=0.05), target_power=0.8
    )
    admission = 1 - (2 * 49 / 2**48) ** 4  # B = 1 - (1 - A)^4 with 1 - A = 2*49/2^48
    expected = math.sqrt(1 / 12) * (t.isf(0.025, 184) - norm.isf(0.8 / admission))
    assert r.n == 4
    assert r.delta == pytest.approx(expected, rel=1e-12)


def test_power_at_the_mde_is_the_target():
    baseline, procedure = _baseline(0.5, 48), _procedure(alpha=0.05)
    mde = switchback_window_minimum_detectable_effect(4, baseline, procedure, target_power=0.8)
    assert mde.delta is not None
    power_at_mde = switchback_window_power(4, mde.delta, baseline, procedure).power
    assert power_at_mde == pytest.approx(0.8, rel=1e-9)


def test_mde_at_one_unit_is_unattained_when_admission_is_below_target():
    # one unit at T = 4: B = A = 6/16 = .375 <= .8
    mde = switchback_window_minimum_detectable_effect(
        1, _baseline(0.5, 4), _procedure(), target_power=0.8
    )
    assert (mde.delta, mde.delta_unavailable_reason) == (None, "unattained")


def test_required_size_at_one_unit_admission_is_finite():
    # hand arithmetic: power .8001 at N = 86, .7954 at N = 85
    baseline, procedure = _baseline(0.5, 4), _procedure(alpha=0.05)
    size = switchback_window_required_size(1.0, baseline, procedure, target_power=0.8)
    assert size.n == 86
    assert size.power is not None and size.power >= 0.8
    power_at_85 = switchback_window_power(85, 1.0, baseline, procedure).power
    assert power_at_85 is not None and power_at_85 < 0.8


def test_required_size_is_the_first_unit_count_reaching_target():
    baseline, procedure = _baseline(0.5, 48), _procedure(alpha=0.05)
    r = switchback_window_required_size(1.0, baseline, procedure, target_power=0.8)
    assert r.n == 3  # power about .389, .678, .847 at N = 1, 2, 3
    assert r.power is not None and r.power >= 0.8
    power_before = switchback_window_power(2, 1.0, baseline, procedure).power
    assert power_before is not None and power_before < 0.8


def test_required_size_in_the_hundreds_of_thousands_is_the_first_count_reaching_target():
    # normal approximation: (1.96 + 0.8416)**2 * (1/24 + 1/24) / 0.001**2, about 6.5e5 units
    baseline, procedure = _baseline(0.5, 48, sd=1.0), _procedure(alpha=0.05)
    r = switchback_window_required_size(0.001, baseline, procedure, target_power=0.8)
    assert r.n is not None and 600_000 < r.n < 700_000
    assert r.power is not None and r.power >= 0.8
    power_before = switchback_window_power(r.n - 1, 0.001, baseline, procedure).power
    assert power_before is not None and power_before < 0.8


def test_required_size_beyond_the_search_cap_is_unrepresentable():
    # normal approximation needs about 6.5e9 units, above the 2**20 cap
    r = switchback_window_required_size(
        0.00001, _baseline(0.5, 48, sd=1.0), _procedure(alpha=0.05), target_power=0.8
    )
    assert (r.n, r.n_unavailable_reason) == (None, "unrepresentable")


def test_zero_effect_is_not_favorable():
    r = switchback_window_required_size(0.0, _baseline(0.5, 48), _procedure(), target_power=0.8)
    assert (r.n, r.n_unavailable_reason) == (None, "non_favorable_effect")


def test_mde_below_the_expected_window_bound_is_unavailable():
    # (1 - p) * 4 = 1 < 2
    r = switchback_window_minimum_detectable_effect(
        1, _baseline(0.75, 4), _procedure(), target_power=0.8
    )
    assert (r.delta, r.delta_unavailable_reason) == (None, "insufficient_expected_windows")
    assert r.n == 1
    assert r.admission_probability == pytest.approx(0.2109375)  # 6 * .75^2 * .25^2


def test_unit_grain_required_size_below_the_expected_window_bound_is_unavailable():
    r = switchback_window_required_size(1.0, _baseline(0.75, 4), _procedure(), target_power=0.8)
    assert (r.n, r.n_unavailable_reason) == (None, "insufficient_expected_windows")


def test_unit_grain_zero_variance_below_the_window_bound_is_degenerate():
    # (1 - p) * 4 = 1 < 2; zero variance is decided before the window bound
    r = switchback_window_required_size(
        1.0, _baseline(0.75, 4, sd=0.0), _procedure(), target_power=0.8
    )
    assert (r.n, r.n_unavailable_reason) == (None, "degenerate_zero_variance")


def test_shared_zero_variance_below_the_window_bound_is_degenerate():
    # p * 4 = 3 and (1 - p) * 4 = 1 < 2 at the minimum shared count
    baseline = _baseline(0.75, None, sd=0.0, independence="shared_block")
    r = switchback_window_required_size(1.0, baseline, _procedure(), target_power=0.8)
    assert (r.n, r.n_unavailable_reason) == (None, "degenerate_zero_variance")


def test_zero_variance_power_is_degenerate_below_the_window_bound():
    r = switchback_window_power(4, 1.0, _baseline(0.75, 4, sd=0.0), _procedure())
    assert (r.power, r.power_unavailable_reason) == (None, "degenerate_zero_variance")


def test_shared_required_size_skips_sizes_below_the_expected_window_bound():
    baseline = _baseline(0.75, None, independence="shared_block")
    r = switchback_window_required_size(20.0, baseline, _procedure(alpha=0.05), target_power=0.6)
    assert r.n == 8
    assert r.power == pytest.approx(0.632537841796875, rel=1e-6)  # A(8); Phi term is about 1


def test_mde_at_p_three_quarters_matches_hand_arithmetic():
    # p = .75, T = 8, sd = 2 in both arms, four units, two-sided alpha = .05, target .1
    # a = P(2 <= Bin(8, .75) <= 6) = 20727 / 32768; B = 1 - (1 - a)^4; kbar = 4a / B
    # V_kbar = 8 / (3 kbar); df_kbar = 40 kbar / 23
    baseline, procedure = _baseline(0.75, 8), _procedure(alpha=0.05)
    r = switchback_window_minimum_detectable_effect(4, baseline, procedure, target_power=0.1)
    a = 20727 / 32768
    ceiling = 1 - (1 - a) ** 4
    kbar = 4 * a / ceiling
    assert r.df == pytest.approx(40 * kbar / 23, rel=1e-12)
    assert r.delta == pytest.approx(
        math.sqrt(8 / (3 * kbar)) * (t.isf(0.025, 40 * kbar / 23) - norm.isf(0.1 / ceiling)),
        rel=1e-12,
    )


def test_public_solvers_dispatch_window_baselines():
    baseline, procedure = _baseline(0.5, 48), _procedure(alpha=0.05)
    assert switchback_achieved_power(4, 1.0, baseline, _PLAN) == switchback_window_power(
        4, 1.0, baseline, procedure
    )
    assert switchback_minimum_detectable_effect(
        4, baseline, _PLAN
    ) == switchback_window_minimum_detectable_effect(4, baseline, procedure, target_power=0.8)
    assert switchback_required_blocks_or_units(
        1.0, baseline, _PLAN
    ) == switchback_window_required_size(1.0, baseline, procedure, target_power=0.8)


@pytest.mark.parametrize("solver", ["minimum_detectable_effect", "required_size"])
def test_forecast_adjusted_procedure_refuses_in_both_solvers(solver):
    with pytest.raises(CodedError) as caught:
        _call_window_solver(solver, _baseline(0.5, 48), _procedure(forecast_column="forecast"))
    assert caught.value.code == "power.switchback.plan"


def test_mde_target_the_null_already_meets_returns_the_null():
    # Power at the null is B * Phi(-t_crit) ~ .024 here, so target .02 is met at delta = null_abs.
    procedure = _procedure()
    result = switchback_window_minimum_detectable_effect(
        4, _baseline(0.5, 48), procedure, target_power=0.02
    )
    assert result.delta == procedure.null_abs
    assert result.delta_unavailable_reason is None
    assert result.power is not None and result.power >= 0.02


def _window_assignment(p, independence_unit="unit_cycle"):
    return _assignment(p, independence_unit)


def _fixed_count_assignment():
    return SwitchbackAssignment(
        periods_per_cycle=8,
        sequence=FixedCountOrder(treated_periods=4, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )


MATCHED_Y = MATCHED[1]


def _history(observed, *, independence_unit="unit_cycle", denominators=None, windows_per_unit=None):
    return SwitchbackWindowBaseline.from_control_windows(
        assignment=_window_assignment(0.5, independence_unit=independence_unit),
        metric="orders",
        control="control",
        treatment="treatment",
        observed=observed,
        denominators=denominators,
        windows_per_unit=windows_per_unit,
    )


def test_history_spread_is_the_average_over_admitted_splits():
    # Admitted splits have 2 to 6 treated of 8 windows. A random subset's sample variance is
    # unbiased for S² = 47/7, so both arms' averages over the splits equal S².
    splits = [s for n in range(2, 7) for s in combinations(range(8), n)]
    assert mean(variance([MATCHED_Y[i] for i in s]) for s in splits) == pytest.approx(
        47 / 7, rel=1e-12
    )
    controls = [[MATCHED_Y[i] for i in range(8) if i not in s] for s in splits]
    assert mean(variance(c) for c in controls) == pytest.approx(47 / 7, rel=1e-12)
    baseline = _history((MATCHED_Y,), windows_per_unit=8)
    assert baseline.sd_control == pytest.approx(
        math.sqrt(_pilot_variance_bound(47 / 7, 7)), rel=1e-12
    )


def test_history_stretches_of_four_pool_by_degrees_of_freedom():
    # Two stretches of four windows: sample variances 15 and 2/3, equal df, so the pool is 47/6.
    baseline = _history((MATCHED_Y,), windows_per_unit=4)
    assert baseline.windows_per_unit == 4
    assert baseline.sd_control == pytest.approx(math.sqrt(_pilot_variance_bound(47 / 6, 6)))


def test_history_stretches_pool_to_df_sum_of_t_minus_one():
    # Four stretches of eight windows, each with sample variance 47/7: df 28.
    baseline = _history((MATCHED_Y + MATCHED_Y,) * 2, windows_per_unit=8)
    assert baseline.windows_per_unit == 8
    assert baseline.sd_control == pytest.approx(math.sqrt(_pilot_variance_bound(47 / 7, 28)))
    assert baseline.sd_treated == baseline.sd_control


def test_history_remainder_windows_are_dropped():
    # The ninth window of each unit is not part of any stretch of eight; its zero must not count.
    baseline = _history((MATCHED_Y + MATCHED_Y + (0.0,),) * 2, windows_per_unit=8)
    assert baseline.sd_control == pytest.approx(math.sqrt(_pilot_variance_bound(47 / 7, 28)))


def test_shared_history_duplicated_roster_gives_the_same_spread():
    shared = _history((MATCHED_Y, MATCHED_Y), independence_unit="shared_block")
    unit = _history((MATCHED_Y,))
    assert shared.windows_per_unit is None
    assert shared.sd_control == pytest.approx(unit.sd_control)
    assert shared.sd_control == pytest.approx(math.sqrt(_pilot_variance_bound(47 / 7, 7)))


def test_ratio_history_with_unit_denominators_matches_the_mean_history():
    # Unit denominators of one make the ratio r = mean(y); the linearized contributions are y - r.
    ratio = _history((MATCHED_Y,) * 2, denominators=((1.0,) * 8,) * 2)
    unit_mean = _history((MATCHED_Y,) * 2)
    assert ratio.sd_control == pytest.approx(unit_mean.sd_control)


def test_ratio_history_linearizes_each_stretch_at_its_own_ratio():
    # Denominators alternate 1, 2. Stretch 1: r = 80/12 = 20/3, D̄ = 3/2, SS_yy = 47,
    # SS_yd = -5, SS_dd = 2, so its spread is (47 + 200/3 + 800/9) / ((9/4)·7) = 7292/567.
    # Stretch 2 is the same plus 5 to every outcome: r = 120/12 = 10 and the spread is 1388/63.
    # Pooled over df 14: (7292/567 + 12492/567) / 2 = 9892/567.
    shifted = tuple(y + 5 for y in MATCHED_Y)
    baseline = _history((MATCHED_Y + shifted,), denominators=((1.0, 2.0) * 8,), windows_per_unit=8)
    assert baseline.sd_control == pytest.approx(
        math.sqrt(_pilot_variance_bound(9892 / 567, 14)), rel=1e-12
    )


def test_ratio_history_linearizes_at_the_ratio_across_units():
    # R = (12 + 48)/(8 + 16) = 5/2 and D̄ = 3. Unit 1 has SS_yy = 14, SS_yd = 6, SS_dd = 4, so
    # 14 - 30 + 25 = 9; unit 2 has a constant denominator and SS_yy = 16. Over 9·3 each, pooled.
    baseline = _history(((1, 2, 3, 6), (10, 10, 14, 14)), denominators=((1, 1, 3, 3), (4, 4, 4, 4)))
    assert baseline.sd_control == pytest.approx(
        math.sqrt(_pilot_variance_bound(25 / 54, 6)), rel=1e-12
    )


def test_ratio_history_allows_one_unit_with_a_zero_denominator():
    # D̄ = 1/2 and both denominators are constant: spreads 0 and (47/7)/(1/4), pooled over df 14.
    baseline = _history(((0,) * 8, MATCHED_Y), denominators=((0,) * 8, (1,) * 8))
    assert baseline.sd_control == pytest.approx(
        math.sqrt(_pilot_variance_bound(94 / 7, 14)), rel=1e-12
    )


def test_shared_ratio_history_plans_from_the_roster_mean():
    # Roster-mean denominators are 3/2 in every window, so the mean ratio is 80/12 and the
    # linearized contributions are y / (3/2) - r: spread (47/7) / (3/2)^2 = 188/63.
    baseline = _history(
        (MATCHED_Y, MATCHED_Y),
        independence_unit="shared_block",
        denominators=((1.0, 2.0) * 4, (2.0, 1.0) * 4),
    )
    assert baseline.windows_per_unit is None
    assert baseline.sd_control == pytest.approx(
        math.sqrt(_pilot_variance_bound(188 / 63, 7)), rel=1e-12
    )


def test_shared_history_pools_stretches_of_the_plan_length():
    # Roster-mean windows split into two stretches of four: SS 45 and 2 at df 3 each, so 47/6 at df 6.
    baseline = _history(
        (MATCHED_Y, MATCHED_Y), independence_unit="shared_block", windows_per_unit=4
    )
    assert baseline.sd_control == pytest.approx(
        math.sqrt(_pilot_variance_bound(47 / 6, 6)), rel=1e-12
    )


def test_history_accepts_numpy_scalars_from_a_frame():
    # Dataframe reads arrive as NumPy scalars; every value here is exact in float32.
    recorded = np.array([MATCHED_Y, MATCHED_Y], dtype=np.float32)
    assert _history(recorded).sd_control == pytest.approx(
        _history((MATCHED_Y, MATCHED_Y)).sd_control, rel=1e-12
    )


def test_history_of_int64_counts_matches_python_ints():
    # Squared deviations of counts near 4e9 overflow int64; the exact path keeps Python ints.
    row = (4_000_000_000, 0, 4_000_000_000, 1, 0, 4_000_000_000, 2, 3)
    from_numpy = _history(np.array([row], dtype=np.int64)).sd_control
    assert from_numpy == _history((row,)).sd_control


@pytest.mark.grid("one case per recorded-history refusal reason")
@pytest.mark.parametrize(
    ("reason", "kwargs"),
    [
        ("history_shorter_than_plan", {"observed": ((1.0,) * 7,) * 2, "windows_per_unit": 8}),
        ("fewer_than_four_windows", {"observed": ((1.0, 2.0, 3.0),) * 2}),
        (
            "zero_denominator",
            {"observed": ((1.0,) * 8,), "denominators": ((0.0,) * 8,), "windows_per_unit": 8},
        ),
        ("history_shape", {"observed": ((1.0,) * 8, (1.0,) * 7)}),
        ("history_shape", {"observed": ((1.0,) * 8,), "denominators": ((1.0,) * 7,)}),
        ("history_shape", {"observed": ()}),
        ("history_shape", {"observed": None}),
        ("history_shape", {"observed": (1.0,) * 8}),
        ("history_shape", {"observed": ("12345678",)}),
        ("history_shape", {"observed": ((1.0,) * 8,), "denominators": (1.0,) * 8}),
        ("invalid_plan_length", {"observed": ((1.0,) * 8,), "windows_per_unit": 8.0}),
        ("invalid_plan_length", {"observed": ((1.0,) * 8,), "windows_per_unit": True}),
        ("invalid_history_value", {"observed": ((math.nan,) * 8,)}),
        ("invalid_history_value", {"observed": ((math.inf,) * 8,)}),
        ("invalid_history_value", {"observed": ((1.0,) * 8,), "denominators": ((math.nan,) * 8,)}),
        ("invalid_history_value", {"observed": ((1.0, "x") + (3.0,) * 6,)}),
        ("invalid_history_value", {"observed": ((True,) + (1.0,) * 7,)}),
        ("invalid_history_value", {"observed": (np.ones(8, dtype=bool),)}),
        ("invalid_history_value", {"observed": (("12345678",) + (1.0,) * 7,)}),
    ],
)
def test_history_refusal_names_the_reason(reason, kwargs):
    with pytest.raises(CodedError) as caught:
        _history(**kwargs)
    assert caught.value.code == "power.switchback.baseline"
    assert caught.value.context["reason"] == reason


@pytest.mark.parametrize(
    ("assignment", "reason", "route_names"),
    [
        (_fixed_count_assignment(), "non_window_law", "SwitchbackBaseline"),
        (_window_assignment({"B": 0.2, "C": 0.2}), "several_arm_history", "planning_baseline"),
    ],
)
def test_history_of_an_unplannable_law_refuses_with_its_route(assignment, reason, route_names):
    with pytest.raises(CodedError) as caught:
        SwitchbackWindowBaseline.from_control_windows(
            assignment=assignment,
            metric="orders",
            control="control",
            treatment="treatment",
            observed=(MATCHED_Y,),
        )
    assert caught.value.code == "power.switchback.baseline"
    assert caught.value.context["reason"] == reason
    assert route_names in str(caught.value.context["route"])


def test_per_arm_fixed_count_design_value_bounds_the_pairs():
    assignment = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    design = switchback_schedule_refusal_probability(assignment, 4)
    pairs = [switchback_schedule_refusal_probability(assignment, 4, arm=arm) for arm in ("B", "C")]
    assert max(pairs) <= design <= sum(pairs)


def test_window_relative_mde_times_control_level_is_the_additive_mde():
    r = switchback_window_minimum_detectable_effect(
        4, _baseline(p=0.5, T=48, sd=2.0, mean_control=2.0), _procedure(), target_power=0.8
    )
    assert r.mde_relative is not None
    assert r.mde_relative * 2.0 == pytest.approx(r.delta, rel=1e-15)


def test_window_bounds_probability_four_stores():
    # Admission is 1 - (2 * 49 / 2^48)^4, which is 1 to binary64. lambda = sqrt(4 * 0.5 * 48) / 2 = sqrt(24).
    r = switchback_window_power(
        4, 1.0, _baseline(p=0.5, T=48, sd=2.0, mean_control=1.0), _procedure()
    )
    admission = 1 - (2 * 49 / 2**48) ** 4
    expected = admission * nct.sf(t.isf(0.025, 184), 184, math.sqrt(24))
    assert r.relative_bounds_probability == pytest.approx(expected, rel=1e-9)


def test_window_bounds_probability_carries_the_admission_factor():
    # One store, four windows, p = 1/2: a unit is kept with probability C(4,2)/2^4 = 3/8, so admission is 3/8.
    # K-bar = 1, df = 2 (two windows per arm), lambda = 1 * sqrt(1 * 1/2 * 4) / 2 = sqrt(2)/2.
    r = switchback_window_power(
        1, 1.0, _baseline(p=0.5, T=4, sd=2.0, mean_control=1.0), _procedure()
    )
    assert r.admission_probability == pytest.approx(3 / 8, rel=1e-12)
    assert r.df == pytest.approx(2.0)
    expected = 3 / 8 * nct.sf(t.isf(0.025, 2), 2, math.sqrt(2) / 2)
    assert r.relative_bounds_probability == pytest.approx(expected, rel=1e-9)


def test_window_zero_control_spread_gives_zero_bounds_probability():
    # The treated spread still gives a df, so zero control spread is 0.0 rather than null.
    r = switchback_window_power(
        4,
        1.0,
        _baseline(p=0.5, T=48, sd=2.0, sd_control=0.0, sd_treated=2.0, mean_control=1.0),
        _procedure(),
    )
    assert r.df is not None
    assert r.relative_bounds_probability == 0.0


def test_window_both_spreads_zero_leaves_bounds_null():
    r = switchback_window_power(
        4, 1.0, _baseline(p=0.5, T=48, sd=0.0, mean_control=1.0), _procedure()
    )
    assert r.df is None
    assert r.relative_bounds_probability is None
    assert r.relative_bounds_probability_unavailable_reason == "degenerate_zero_variance"


def test_planner_control_variance_is_the_runtime_control_moment():
    # Three series of 48 windows, each with n0 = (1 - p) T = 24 control windows. Unit keep
    # probability is ~1 at 48 windows, so K-bar = 3 and the planner's lambda^2 = mu^2 / var_c.
    flags = tuple(i % 2 == 0 for i in range(48))

    def outcomes(offset, step):
        return tuple(offset + (i * step) % 7 for i in range(48))

    units = ((flags, outcomes(5, 3)), (flags, outcomes(8, 2)), (flags, outcomes(6, 5)))
    stats = _make_window_stats(*units)
    mean_c, _, var_c, _ = window_control_moments(stats.series)
    control_spreads = [
        variance([y for f, y in zip(flags, ys, strict=True) if not f]) for _, ys in units
    ]
    baseline = SwitchbackWindowBaseline(
        assignment=_assignment(0.5, "unit_cycle"),
        metric="orders",
        control_group="control",
        treatment_group="treatment",
        windows_per_unit=48,
        sd_control=math.sqrt(mean(control_spreads)),
        sd_treated=math.sqrt(mean(control_spreads)),
        mean_control=float(mean_c),
    )
    r = switchback_window_power(3, 1.0, baseline, _procedure())
    lam = math.sqrt(float(mean_c) ** 2 / float(var_c))
    expected = r.admission_probability * nct.sf(t.isf(0.025, r.df), r.df, lam)
    assert r.relative_bounds_probability == pytest.approx(expected, rel=1e-9)


def test_window_relative_fields_are_not_requested_without_a_control_level():
    power = switchback_window_power(4, 1.0, _baseline(p=0.5, T=48, sd=2.0), _procedure())
    assert power.relative_bounds_probability is None
    assert power.relative_bounds_probability_unavailable_reason == "not_requested"
    mde = switchback_window_minimum_detectable_effect(
        4, _baseline(p=0.5, T=48, sd=2.0), _procedure(), target_power=0.8
    )
    assert mde.mde_relative is None
    assert mde.mde_relative_unavailable_reason == "not_requested"


def test_window_bounds_probability_names_the_df_reason_when_df_is_null():
    r = switchback_window_power(
        4, 1.0, _baseline(p=0.1, T=4, sd=2.0, mean_control=1.0), _procedure()
    )
    assert r.df is None
    assert r.relative_bounds_probability is None
    assert r.relative_bounds_probability_unavailable_reason == "insufficient_expected_windows"


def test_pilot_control_level_is_the_window_weighted_control_mean():
    # Series a and b each hold six windows: control means 8 and 5, so the level is 6.5.
    baseline = _window_pilot_baseline(units={"a": A6, "b": B6}, independence_unit="unit_cycle")
    assert baseline.mean_control == pytest.approx(6.5, rel=1e-12)


def test_planned_control_level_equals_the_runtime_control_moment():
    # Four and five windows: count weights give 57/9, a plain average of the two means gives 6.5.
    stats = _make_window_stats(A, B)
    baseline = SwitchbackWindowBaseline.from_pilot(stats, _assignment(0.5, "unit_cycle"))
    runtime_mean_c, _, _, _ = window_control_moments(stats.series)
    assert baseline.mean_control == pytest.approx(57 / 9, rel=1e-12)
    assert baseline.mean_control == pytest.approx(float(runtime_mean_c), rel=1e-15)


def test_ratio_pilot_has_no_percent_base():
    ratio_a = (*A, (1, 1, 1, 1))
    ratio_b = (*B, (1, 1, 1, 1, 1))
    stats = _make_window_stats(ratio_a, ratio_b, aggregation="ratio")
    baseline = SwitchbackWindowBaseline.from_pilot(stats, _assignment(0.5, "unit_cycle"))
    assert baseline.mean_control is None


def _arm_baseline(probabilities, windows, arms, *, independence="unit_cycle"):
    """Several-arm window baseline; arms maps each treated group to (sd_treated, sd_control, mean_control)."""
    shared = independence == "shared_block"
    return SwitchbackWindowBaseline(
        assignment=SwitchbackAssignment(
            sequence=BernoulliWindowOrder(
                probability_treated=probabilities, independence_unit=independence
            ),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
        metric="orders",
        control_group="control",
        windows_per_unit=None if shared else windows,
        sd_control={group: sd_c for group, (_, sd_c, _) in arms.items()},
        sd_treated={group: sd_t for group, (sd_t, _, _) in arms.items()},
        mean_control={group: mean for group, (_, _, mean) in arms.items()},
    )


_ARMS = {"a": (2.0, 2.0, 10.0), "b": (4.0, 2.0, 10.0)}
_ARM_P = {"a": 0.3, "b": 0.2}


def test_several_arm_pair_admits_on_its_own_probability_against_control():
    baseline = _arm_baseline(_ARM_P, 16, _ARMS)
    result = switchback_achieved_power(40, 0.5, baseline, _PLAN, arm="a")
    # Control keeps the mass the arms leave: 1 - 0.3 - 0.2 = 0.5. The pair admits a window
    # law when the arm and the control each number at least two of the 16 windows.
    windows, p_arm, p_control = 16, 0.3, 0.5
    admitted = sum(
        math.comb(windows, a)
        * math.comb(windows - a, c)
        * p_arm**a
        * p_control**c
        * (1 - p_arm - p_control) ** (windows - a - c)
        for a in range(2, windows + 1)
        for c in range(2, windows - a + 1)
    )
    assert result.arm == "a"
    assert result.admission_probability == pytest.approx(1 - (1 - admitted) ** 40, rel=1e-12)


def test_several_arm_power_plans_each_arm_at_its_share_of_alpha():
    baseline = _arm_baseline(_ARM_P, 16, _ARMS)
    result = switchback_achieved_power(40, 0.5, baseline, _PLAN, arm="b")
    assert result.standard_error is not None
    # Two treated arms split alpha: each arm's two-sided test runs at 0.025.
    critical = t.isf(0.025 / 2, result.df)
    expected = result.admission_probability * norm.cdf(0.5 / result.standard_error - critical)
    assert result.power == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("planned", "replayed"),
    [
        (
            lambda baseline: switchback_achieved_power(40, 0.5, baseline, _PLAN, arm="b"),
            lambda baseline, rule: switchback_window_power(40, 0.5, baseline, rule, arm="b"),
        ),
        (
            lambda baseline: switchback_minimum_detectable_effect(40, baseline, _PLAN, arm="b"),
            lambda baseline, rule: switchback_window_minimum_detectable_effect(
                40, baseline, rule, target_power=0.8, arm="b"
            ),
        ),
        (
            lambda baseline: switchback_required_blocks_or_units(0.5, baseline, _PLAN, arm="b"),
            lambda baseline, rule: switchback_window_required_size(
                0.5, baseline, rule, target_power=0.8, arm="b"
            ),
        ),
    ],
    ids=["power", "minimum_effect", "required_size"],
)
def test_several_arm_result_records_its_per_arm_rule(planned, replayed):
    baseline = _arm_baseline(_ARM_P, 16, _ARMS)
    result = planned(baseline)
    # The result records the rule each arm is judged under, so replaying it reproduces the result.
    assert result.power is not None
    assert result.procedure.alpha == _primary_arm_level(0.05, 1, 2)
    assert replayed(baseline, result.procedure) == result


def test_several_arm_power_without_an_arm_refuses_and_names_the_arm_route():
    baseline = _arm_baseline(_ARM_P, 16, _ARMS)
    with pytest.raises(CodedError) as caught:
        switchback_achieved_power(40, 0.5, baseline, _PLAN)
    assert caught.value.code == "power.switchback.arm"


def test_several_arm_power_with_an_unknown_arm_refuses():
    baseline = _arm_baseline(_ARM_P, 16, _ARMS)
    with pytest.raises(CodedError) as caught:
        switchback_achieved_power(40, 0.5, baseline, _PLAN, arm="zz")
    assert caught.value.code == "power.switchback.arm"


def test_several_arm_required_size_without_an_arm_is_the_size_every_arm_attains():
    baseline = _arm_baseline(_ARM_P, 16, _ARMS)
    sizes: list[int] = []
    for group in _ARM_P:
        size = switchback_required_blocks_or_units(
            0.5, baseline, _PLAN, target_power=0.8, arm=group
        ).n
        assert size is not None
        sizes.append(size)
    overall = switchback_required_blocks_or_units(0.5, baseline, _PLAN, target_power=0.8)
    assert overall.n == max(sizes)


def test_several_arm_minimum_effect_without_an_arm_reports_the_hardest_arm():
    baseline = _arm_baseline(_ARM_P, 16, _ARMS)
    per_arm = {
        group: switchback_minimum_detectable_effect(
            40, baseline, _PLAN, target_power=0.8, arm=group
        )
        for group in _ARM_P
    }
    overall = switchback_minimum_detectable_effect(40, baseline, _PLAN, target_power=0.8)
    deltas: dict[str, float] = {}
    for group in _ARM_P:
        delta = per_arm[group].delta
        assert delta is not None
        deltas[group] = delta
    hardest = max(deltas, key=deltas.__getitem__)
    assert overall.arm == hardest
    assert overall.delta == pytest.approx(deltas[hardest])


def test_several_arm_pilot_gives_each_arm_its_own_two_arm_spreads():
    assignment = SwitchbackAssignment(
        sequence=BernoulliWindowOrder(probability_treated=_ARM_P, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    other = ((False, True, True, False, True), (3, 8, 6, 2, 9))
    stats_a = _make_window_stats(A, B, treatment_group="a")
    stats_b = _make_window_stats(A, other, treatment_group="b")
    pilot = WindowArmComparisons(
        metric="orders",
        control_group="control",
        independence_grain="unit_cycle",
        treatment_probabilities={"a": 0.3, "b": 0.2},
        comparisons=(stats_a, stats_b),
        windows=4,
    )
    baseline = SwitchbackWindowBaseline.from_pilot(pilot, assignment)
    pair_a = SwitchbackWindowBaseline.from_pilot(stats_a, _assignment(0.5, "unit_cycle"))
    pair_b = SwitchbackWindowBaseline.from_pilot(stats_b, _assignment(0.5, "unit_cycle"))
    assert baseline.treated_arms == ("a", "b")
    assert isinstance(baseline.sd_treated, dict)
    assert isinstance(baseline.sd_control, dict)
    assert isinstance(baseline.mean_control, dict)
    assert baseline.sd_treated["a"] == pytest.approx(pair_a.sd_treated)
    assert baseline.sd_control["b"] == pytest.approx(pair_b.sd_control)
    assert baseline.mean_control["a"] == pytest.approx(pair_a.mean_control)


def test_two_arm_baseline_serializes_scalar_spreads_and_its_group():
    baseline = SwitchbackWindowBaseline.from_pilot(
        _make_window_stats(A, B), _assignment(0.5, "unit_cycle")
    )
    payload = baseline.model_dump(mode="json")
    assert payload["treatment_group"] == "treatment"
    assert isinstance(payload["sd_control"], float)
    assert isinstance(payload["sd_treated"], float)


def _several_arm_pilot_baseline(*, ratio=False) -> SwitchbackWindowBaseline:
    assignment = SwitchbackAssignment(
        sequence=BernoulliWindowOrder(probability_treated=_ARM_P, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    other = ((False, True, True, False, True), (3, 8, 6, 2, 9))
    aggregation = "ratio" if ratio else "sum"

    def with_denominators(*series):
        if not ratio:
            return series
        return tuple((*unit, (1,) * len(unit[1])) for unit in series)

    pilot = WindowArmComparisons(
        metric="orders",
        control_group="control",
        independence_grain="unit_cycle",
        treatment_probabilities=_ARM_P,
        comparisons=(
            _make_window_stats(
                *with_denominators(A, B), treatment_group="a", aggregation=aggregation
            ),
            _make_window_stats(
                *with_denominators(A, other), treatment_group="b", aggregation=aggregation
            ),
        ),
        windows=8,
    )
    return SwitchbackWindowBaseline.from_pilot(pilot, assignment)


def test_two_arm_repr_omits_the_several_arm_fields():
    stats = _make_window_stats(A, B)
    baseline = SwitchbackWindowBaseline.from_pilot(stats, _assignment(0.5, "unit_cycle"))
    text = repr(baseline)
    assert text.startswith("SwitchbackWindowBaseline(assignment=")
    assert "treatment_group='treatment'" in text
    assert "metric_kind" not in text


def test_several_arm_repr_shows_its_metric_kind():
    text = repr(_several_arm_pilot_baseline(ratio=True))
    assert "metric_kind='ratio'" in text
