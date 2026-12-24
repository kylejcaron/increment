"""Kernel rows and properties: moments, estimate_pair and planning."""

import math
import pickle

import numpy as np
import pytest
from incr.errors import InvalidArgument, OutOfRange
from incr.estimate import estimate_pair
from incr.moments import Moments
from incr.planning import Baseline, mde, power, sample_size
from scipy import stats

SHAPES = [("mean", False), ("mean", True), ("ratio", False), ("ratio", True)]
shapes = pytest.mark.parametrize(("kind", "adjusted"), SHAPES)
LEVELS = {"control_level", "treatment_level", "diff"}
ABSOLUTE = LEVELS | {"diff_se", "diff_df", "diff_interval", "p_value"}
FIELDS = ABSOLUTE | {"lift", "lift_interval"}
PAIR = [[1.0], [2.0]]


def arms(kind, adjusted):
    """Control and treatment columns y, [w], [x], on a 1/64 grid so that a 1e9 offset is exact."""
    rng = np.random.default_rng(20261224)
    out = []
    for size, effect in ((400, 0.0), (500, 0.3)):
        x = rng.normal(5.0, 2.0, size)
        y = 10.0 + effect + 0.8 * x + rng.normal(0.0, 1.0, size)
        columns = [y]
        if kind == "ratio":
            columns.append(rng.uniform(2.0, 4.0, size) + 0.1 * x)
        if adjusted:
            columns.append(x)
        out.append(np.round(np.column_stack(columns) * 64) / 64)
    return out


def run(control, treatment, kind, adjusted, alpha=0.05, alternative="two-sided"):
    """estimate_pair on the moments of two arrays."""
    settings = {"kind": kind, "adjusted": adjusted, "alpha": alpha, "alternative": alternative}
    return estimate_pair(Moments.from_values(control), Moments.from_values(treatment), **settings)


def numbers(est):
    """An estimate's numbers: six on the absolute scale, then df, lift, its bounds and p."""
    diff, lift = est.diff_interval, est.lift_interval
    absolute = [est.control_level, est.treatment_level, est.diff, est.diff_se]
    absolute += [diff.lower, diff.upper]
    return [*absolute, est.diff_df, est.lift, lift.lower, lift.upper, est.p_value]


def approx(expected):
    """Agreement to the kernel's relative tolerance."""
    return pytest.approx(expected, rel=1e-9)


@shapes
def test_arm_swap_negates_both_contrasts(kind, adjusted):
    control, treatment = arms(kind, adjusted)
    forward = numbers(run(control, treatment, kind, adjusted))
    level_c, level_t, diff, se, low, high, df, lift, lift_low, lift_high, p_value = forward
    negated_logs = [1 / (1 + value) - 1 for value in (lift, lift_high, lift_low)]
    expected = [level_t, level_c, -diff, se, -high, -low, df, *negated_logs, p_value]
    assert numbers(run(treatment, control, kind, adjusted)) == approx(expected)


@shapes
def test_rescaling_columns_moves_only_the_absolute_scale(kind, adjusted):
    control, treatment = arms(kind, adjusted)
    scale = np.array([3.0] + [0.5] * (kind == "ratio") + [7.0] * adjusted)
    factor = 6.0 if kind == "ratio" else 3.0
    expected = numbers(run(control, treatment, kind, adjusted))
    expected[:6] = [factor * value for value in expected[:6]]
    assert numbers(run(control * scale, treatment * scale, kind, adjusted)) == approx(expected)


@pytest.mark.parametrize("adjusted", [False, True])
def test_outcome_offset_of_1e9_leaves_diff_se_unchanged(adjusted):
    control, treatment = arms("mean", adjusted)
    base = run(control, treatment, "mean", adjusted)
    moved = run(control + 1e9, treatment + 1e9, "mean", adjusted)
    assert (moved.diff_se, moved.diff_df) == approx((base.diff_se, base.diff_df))


@pytest.mark.parametrize("kind", ["mean", "ratio"])
def test_covariate_offset_of_1e9_changes_nothing(kind):
    control, treatment = arms(kind, True)
    offset = np.zeros(control.shape[1])
    offset[-1] = 1e9
    moved = run(control + offset, treatment + offset, kind, True)
    assert numbers(moved) == approx(numbers(run(control, treatment, kind, True)))


@pytest.mark.parametrize("offset", [0.0, 1e9])
def test_merged_moments_equal_pooled(offset):
    control, treatment = (values + offset for values in arms("ratio", True))
    pooled, other = Moments.from_values(control), Moments.from_values(treatment)
    own = [Moments.from_values(part) for part in (control[:7], control[7:150], control[150:])]
    same = [Moments.from_values(part, pivot=control[3]) for part in (control[:7], control[7:])]
    settings = {"kind": "ratio", "adjusted": True, "alpha": 0.05, "alternative": "two-sided"}
    for merged in (own[0] + own[1] + own[2], same[0] + same[1]):
        assert merged.n == pooled.n
        assert merged.mean == approx(pooled.mean)
        assert merged.cov == approx(pooled.cov)
        errors = [estimate_pair(arm, other, **settings).diff_se for arm in (merged, pooled)]
        assert errors[0] == approx(errors[1])


@shapes
def test_row_order_is_irrelevant(kind, adjusted):
    control, treatment = arms(kind, adjusted)
    rng = np.random.default_rng(7)
    shuffled = run(rng.permutation(control), rng.permutation(treatment), kind, adjusted)
    assert numbers(shuffled) == approx(numbers(run(control, treatment, kind, adjusted)))


@shapes
def test_one_sided_bounds_are_two_sided_bounds_at_twice_alpha(kind, adjusted):
    data = (*arms(kind, adjusted), kind, adjusted)
    two, greater, less = run(*data, 0.1), run(*data, 0.05, "greater"), run(*data, 0.05, "less")
    assert greater.p_value + less.p_value == approx(1.0)
    assert two.p_value == approx(2 * min(greater.p_value, less.p_value))
    assert greater.diff_interval.level == less.lift_interval.level == approx(0.95)
    _, _, _, _, low, high, _, _, lift_low, lift_high, _ = numbers(two)
    inf = math.inf
    assert numbers(greater)[4:6] + numbers(greater)[8:10] == approx([low, inf, lift_low, inf])
    assert numbers(less)[4:6] + numbers(less)[8:10] == approx([-inf, high, -1.0, lift_high])


def test_unadjusted_mean_is_the_welch_test():
    control, treatment = arms("mean", False)
    est = run(control, treatment, "mean", False)
    welch = stats.ttest_ind(treatment[:, 0], control[:, 0], equal_var=False)
    bounds = welch.confidence_interval(0.95)
    assert (est.diff / est.diff_se, est.diff_df) == approx((welch.statistic, welch.df))
    assert (est.diff_interval.lower, est.diff_interval.upper) == approx((bounds.low, bounds.high))
    assert est.lift == approx(treatment.mean() / control.mean() - 1)
    negative = run(-control, -treatment, "mean", False)
    assert (negative.reason, negative.p_value) == ("nonpositive_level", approx(welch.pvalue))


@shapes
def test_p_value_agrees_with_the_lift_interval(kind, adjusted):
    control, treatment = arms(kind, adjusted)
    p_value = run(control, treatment, kind, adjusted).p_value
    bounds = run(control, treatment, kind, adjusted, alpha=p_value).lift_interval
    assert min(abs(bounds.lower), abs(bounds.upper)) == pytest.approx(0.0, abs=1e-12)


def test_adjusted_mean_is_the_welch_test_on_fixed_slope_residuals():
    control, treatment = arms("mean", True)
    cov_c, cov_t = np.cov(control.T) / len(control), np.cov(treatment.T) / len(treatment)
    theta = (cov_c[0, 1] + cov_t[0, 1]) / (cov_c[1, 1] + cov_t[1, 1])
    residuals = [values[:, :1] - theta * values[:, 1:] for values in (control, treatment)]
    adjusted, plain = run(control, treatment, "mean", True), run(*residuals, "mean", False)
    assert numbers(adjusted)[2:7] == approx(numbers(plain)[2:7])
    total = len(control) * adjusted.control_level + len(treatment) * adjusted.treatment_level
    assert total == approx(control[:, 0].sum() + treatment[:, 0].sum())


@pytest.mark.parametrize(
    ("reason", "kind", "adjusted", "control", "treatment", "present"),
    [
        ("too_few_units", "mean", False, [[1.0]], PAIR, set()),
        ("zero_denominator", "ratio", False, [[1, -1], [2, 1]], [[1, 1], [2, 3]], set()),
        ("constant_covariate", "mean", True, [[1, 5], [2, 5]], [[1, 6], [3, 6]], set()),
        ("zero_variance", "mean", False, [[0.1]] * 3, [[0.3]] * 3, LEVELS),
        ("nonpositive_level", "mean", False, [[-1.0], [-2.0]], PAIR, ABSOLUTE),
        ("out_of_range", "mean", False, [[1e31], [3e31]], PAIR, set()),
        ("out_of_range", "mean", False, [[0.0], [1e-31]], PAIR, set()),
    ],
)
def test_unavailable_rows_carry_a_reason(reason, kind, adjusted, control, treatment, present):
    est = run(control, treatment, kind, adjusted)
    assert est.reason == reason
    assert (est.n_control, est.n_treatment) == (len(control), len(treatment))
    assert {field for field in FIELDS if getattr(est, field) is not None} == present


BASELINES = {
    "mean": lambda: Baseline.mean(10.0, 4.0),
    "cuped": lambda: Baseline.mean(10.0, 4.0, rho=0.6),
    "conversion": lambda: Baseline.conversion(0.1),
    "ratio": lambda: Baseline.ratio(6.0, 3.0, 4.0, 1.5, 0.4),
}


def test_sample_size_matches_the_hand_derived_rows():
    assert sample_size(Baseline.mean(1.0, 2**0.5), lift=0.20).n_control == 801
    assert sample_size(Baseline.conversion(0.1), lift=0.05).n_control == 57780


def test_ratio_baseline_is_the_mean_baseline_of_the_linearized_ratio():
    sd = (4.0**2 - 2 * 2.0 * 0.4 * 4.0 * 1.5 + 2.0**2 * 1.5**2) ** 0.5 / 3.0
    bases = BASELINES["ratio"](), Baseline.mean(2.0, sd)
    plans = [sample_size(base, lift=0.05) for base in bases]
    assert plans[0].n_control == plans[1].n_control
    assert plans[0].power == approx(plans[1].power)


@pytest.mark.parametrize(
    ("baseline", "alternative", "allocation", "odds", "lift"),
    [
        ("mean", "two-sided", 0.5, 1.0, -0.05),
        ("cuped", "greater", 0.75, 3.0, 0.05),
        ("conversion", "less", 0.2, 0.25, -1e-3),
        ("ratio", "two-sided", 0.75, 3.0, 1e-3),
    ],
)
def test_sample_size_is_smallest_reaching_target(baseline, alternative, allocation, odds, lift):
    base, test = BASELINES[baseline](), {"lift": lift, "alternative": alternative}
    plan = sample_size(base, power=0.9, allocation=allocation, **test)
    smaller = plan.n_control - 1
    below = power(base, n_control=smaller, n_treatment=math.ceil(smaller * odds), **test)
    assert plan.n_treatment == math.ceil(plan.n_control * odds)
    assert plan.power >= 0.9 > below.power
    at = power(base, n_control=plan.n_control, n_treatment=plan.n_treatment, **test)
    assert at.power == approx(plan.power)


@pytest.mark.parametrize(
    ("baseline", "alternative", "n_control", "n_treatment"),
    [
        ("mean", "two-sided", 2000, None),
        ("cuped", "greater", 800, 3000),
        ("conversion", "less", 2000, None),
        ("ratio", "less", 800, 3000),
    ],
)
def test_mde_returns_the_target_power(baseline, alternative, n_control, n_treatment):
    base = BASELINES[baseline]()
    design = {"n_control": n_control, "n_treatment": n_treatment, "alternative": alternative}
    plan = mde(base, power=0.85, **design)
    assert (plan.lift < 0) == (alternative == "less")
    assert plan.n_treatment == (n_treatment or n_control)
    assert power(base, lift=plan.lift, **design).power == pytest.approx(0.85, abs=1e-6)
    assert power(base, lift=plan.lift * 0.999, **design).power < 0.85


@pytest.mark.parametrize(
    ("call", "error", "field"),
    [
        (lambda b: sample_size(b, lift=0.1, alpha=1e-7), OutOfRange, "alpha"),
        (lambda b: sample_size(b, lift=0.1, alternative="both"), InvalidArgument, "alternative"),
        (lambda b: sample_size(b, lift=0.1, power=0.99999), OutOfRange, "power"),
        (lambda b: sample_size(b, lift=0.1, allocation=0.999), OutOfRange, "allocation"),
        (lambda b: sample_size(b, lift=-1.0), OutOfRange, "lift"),
        (lambda b: sample_size(b, lift=-0.1, alternative="greater"), OutOfRange, "lift"),
        (lambda b: sample_size(b, lift=1e-6), OutOfRange, "lift"),
        (lambda b: power(Baseline.conversion(0.6), lift=1.0, n_control=100), OutOfRange, "lift"),
        (lambda b: power(b, lift=0.1, n_control=10, n_treatment=2e9), OutOfRange, "n_treatment"),
        (lambda b: mde(Baseline.mean(1.0, 1e6), n_control=2), OutOfRange, "power"),
        (lambda b: Baseline.mean(0.0, 1.0), OutOfRange, "mean"),
        (lambda b: Baseline.mean(1.0, 0.0), OutOfRange, "sd"),
        (lambda b: Baseline.mean(1.0, 1.0, rho=1.0), OutOfRange, "rho"),
        (lambda b: Baseline.conversion(1.0), OutOfRange, "rate"),
        (lambda b: Baseline.ratio(1.0, 1.0, 0.0, 0.0, 0.0), OutOfRange, "sd"),
        (lambda b: Baseline.ratio(1.0, 1.0, 1.0, 1.0, 1.5), OutOfRange, "correlation"),
        (lambda b: run(PAIR, PAIR, "mean", False, 0.6), OutOfRange, "alpha"),
        (lambda b: run(PAIR, PAIR, "mean", False, 0.05, "up"), InvalidArgument, "alternative"),
    ],
)
def test_refusals_name_the_field_and_survive_pickling(call, error, field):
    with pytest.raises(error) as raised:
        call(Baseline.mean(10.0, 4.0))
    copy = pickle.loads(pickle.dumps(raised.value))
    code = "invalid_option" if error is InvalidArgument else "out_of_range"
    assert type(copy) is error
    assert (copy.code, copy.field, copy.route) == (code, field, raised.value.route)
    assert copy.route
