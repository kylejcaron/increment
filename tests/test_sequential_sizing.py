"""Sizing an experiment that is looked at: the chance to stop against outside truths, the search,
what is declared from a plan, and the refusals.
"""

import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from scipy import integrate, optimize, special, stats

import increment as incr
from increment.numerics import gap_skewness
from increment.sequential.boundary import Boundary

HALVES = {"allocation": {"control": 0.5, "treatment": 0.5}, "scheme": "independent"}
MEAN = incr.Baseline.mean(10.0, 5.0)
RATE = incr.Baseline.conversion(0.1)


def spec(metric=None, method="asymptotic", looks=14, others=(), design=None, **given):
    named = {"arm": "arm", "control": "control", "unit": "id", "exposed": "day"}
    own = {name: given.pop(name) for name in ("baseline_rate", "segments") if name in given}
    metrics = [metric or (incr.conversion if method == "exact" else incr.mean)("y"), *others]
    plan = incr.Sequential(method=method, looks=looks, **own)
    design = design or incr.Randomized(**HALVES)
    return incr.Spec(metrics=metrics, sequential=plan, design=design, **named | given)


def away(lift, n, sd=0.5):
    """Standard errors of the gap between the arms, for a mean with this sd over its average.

    An increase multiplies every value, and so the spread.
    """
    return lift / (sd * math.sqrt((1 + (1 + lift) ** 2) / n))


def ends(level, looks, tuned=0.05):
    """The boundary on the standardized estimate at each of equally spaced looks."""
    squares = (Boundary.tuned(tuned, looks, k).square(level) for k in range(1, looks + 1))
    return [math.sqrt(float(square)) for square in squares]


def traffic(counts):
    """Read from a log of one row per unit, on the day it came: `counts[d]` units on day d + 1."""
    days = [
        date(2025, 3, 3) + timedelta(days=day) for day, n in enumerate(counts) for _ in range(n)
    ]
    log = pl.DataFrame({"user": range(len(days)), "on": days})
    return incr.Traffic.from_data(log, unit="user", date="on")


# 500 units are in by day 3 and 1,000 by day 13: the curve bends, so the mean of the days differs
# from the days of the mean units.
BENDING = traffic([300, 150, 100, 80, 70, 60, 50, 50, 50, 25, 25, 25, 25, 25, 25, 25])


# The chance to stop


@pytest.mark.parametrize(
    ("role", "side", "level"),
    [
        (None, "two-sided", 0.05),
        (None, "greater", 0.10),  # one tail of a boundary with two
        ("secondary", "greater", 0.05),  # in a family the evidence it is selected by has both
    ],
)
def test_one_look_is_a_normal_tail_beyond_the_boundary(role, side, level):
    plan = spec(incr.mean("y", role=role), looks=1, alternative=side, fdr=0.05)
    found = incr.power(MEAN, plan, lift=0.1, n_control=600)
    [end] = ends(level, 1)
    expected = special.ndtr(away(0.1, 600) - end)
    if side == "two-sided":
        expected += special.ndtr(-away(0.1, 600) - end)
    assert found.power == pytest.approx(expected, rel=1e-9)
    assert (found.n_expected, found.n_total) == (1200, 1200)


@pytest.mark.parametrize(
    ("margin", "gap", "control"),
    [
        ({"margin_lift": 0.1}, 0.3 - 0.9 * 0.2, 0.9**2),  # treatment less (1 + null) times control
        ({"margin_diff": 0.02}, 0.3 - 0.2 + 0.02, 1.0),  # treatment less control, less the margin
    ],
)
def test_the_gap_that_is_planned_is_the_one_a_look_tests(margin, gap, control):
    """Each arm with the variance of its own rate."""
    uneven = {"allocation": {"control": 0.9, "treatment": 0.1}, "scheme": "independent"}
    metric = incr.conversion("y", role="guardrail", better="higher", **margin)
    plan = spec(metric, looks=1, design=incr.Randomized(**uneven))
    found = incr.power(incr.Baseline.conversion(0.2), plan, lift=0.5, n_control=2700)
    # Rates are skewed, so all of the smaller arm is compared with a part of the larger.
    compared = found.sequential.expected_units - 300
    cubes = 0.9 * 0.2 * 0.8 * 0.6 + 0.1 * 0.3 * 0.7 * 0.4
    skewness = cubes / (0.9 * 0.2 * 0.8 + 0.1 * 0.3 * 0.7) ** 1.5
    assert compared < 2700
    assert gap_skewness(skewness, 300, compared) == pytest.approx(0.04, rel=1e-2)
    error = math.sqrt(0.3 * 0.7 / 300 + control * 0.2 * 0.8 / compared)
    [end] = ends(0.10, 1)
    assert (found.n_treatment, found.n_total) == (300, 3000)
    assert found.power == pytest.approx(special.ndtr(gap / error - end), rel=1e-4)


@pytest.mark.parametrize(("lift", "spread"), [(0.3, 1.3), (-0.03, 1.0)])
def test_an_increase_widens_the_spread_of_a_mean_and_a_decrease_leaves_it(lift, spread):
    uneven = {"allocation": {"control": 0.9, "treatment": 0.1}, "scheme": "independent"}
    metric = incr.mean("y", role="guardrail", better="higher", margin_lift=0.2)
    plan = spec(metric, looks=1, design=incr.Randomized(**uneven))
    found = incr.power(MEAN, plan, lift=lift, n_control=900)
    error = 5.0 * math.sqrt(spread**2 / 100 + 0.8**2 / 900)
    [end] = ends(0.10, 1)
    assert found.power == pytest.approx(special.ndtr(10.0 * (lift + 0.2) / error - end), rel=1e-9)


@pytest.mark.parametrize("side", ["two-sided", "greater", "less"])
def test_two_looks_are_an_integral_over_the_first(side):
    lift, n = 0.1, 500
    first, last = ends(0.05 if side == "two-sided" else 0.10, 2)
    drift, half = away(lift, n), math.sqrt(0.5)
    z = stats.norm(drift * half, 1.0)

    def then(beyond):
        def at(one):
            rest = stats.norm(one * half + drift * 0.5, half)
            return z.pdf(one) * (rest.sf(last) if beyond else rest.cdf(-last))

        return integrate.quad(at, -first, first, epsabs=1e-13)[0]

    above, below = z.sf(first) + then(True), z.cdf(-first) + then(False)
    found = incr.power(
        MEAN, spec(looks=2, alternative=side), lift=lift, n_control=n, traffic=BENDING
    )
    chance = {"two-sided": above + below, "greater": above, "less": below}[side]
    assert found.power == pytest.approx(chance, rel=1e-9)
    # A crossing on either side stops the experiment, also one that the test does not look for.
    stopped = z.sf(first) + z.cdf(-first)
    assert found.n_expected == round(n * stopped + 2 * n * (1 - stopped))
    # Each look's chance to stop at that look's day: 500 units by day 3, all 1,000 by day 13.
    assert (found.days, found.entry_days) == (13, 13)  # at most, and not rounded to a week
    assert found.days_expected == round(stopped * 3 + (1 - stopped) * 13)


@pytest.mark.slow
def test_many_looks_are_what_simulated_experiments_do():
    plan = incr.sample_size(MEAN, spec(looks=20), lift=0.1)
    rng, paths = np.random.default_rng(4), 20_000
    n = plan.n_control * np.arange(1, 21) / 20
    steps = rng.normal(0.0, 1.0, (paths, 20)) / math.sqrt(20) + away(0.1, plan.n_control) / 20
    z = np.abs(steps.cumsum(axis=1)) / np.sqrt(np.arange(1, 21) / 20)
    hit = z > ends(0.05, 20)
    at = np.where(hit.any(axis=1), hit.argmax(axis=1), 19)
    assert hit.any(axis=1).mean() == pytest.approx(plan.power, abs=0.012)
    assert 2 * n[at].mean() == pytest.approx(plan.n_expected, rel=0.012)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("expected", "side", "lift"), [(None, "two-sided", 0.4), (0.2, "less", -0.5)]
)
def test_the_exact_method_does_what_its_evidence_does_in_simulated_counts(expected, side, lift):
    """The evidence written out: a Beta prior on each rate over the best single rate."""
    own = {} if expected is None else {"baseline_rate": expected}
    plan = incr.sample_size(
        incr.Baseline.conversion(0.2),
        spec(method="exact", looks=10, alternative=side, **own),
        lift=lift,
    )
    a, b = (1.0, 1.0) if expected is None else (2.0, 8.0)
    n = np.ceil(plan.n_control * np.arange(1, 11) / 10).astype(int)
    rng, evidence, arms = np.random.default_rng(6), 0.0, []
    for rate in (0.2, 0.2 * (1 + lift)):
        x = rng.binomial(np.diff(n, prepend=0), rate, (20_000, 10)).cumsum(axis=1)
        evidence = evidence + special.betaln(a + x, b + n - x) - special.betaln(a, b)
        arms.append(x)
    both = sum(arms)
    evidence -= special.xlogy(both, both / (2 * n)) + special.xlog1py(2 * n - both, -both / (2 * n))
    hit = evidence >= -math.log(0.05)
    at = np.where(hit.any(axis=1), hit.argmax(axis=1), 9)
    assert hit.any(axis=1).mean() == pytest.approx(plan.power, abs=0.015)
    assert 2 * n[at].mean() == pytest.approx(plan.n_expected, rel=0.015)


@pytest.mark.parametrize("method", ["exact", "asymptotic"])
def test_nothing_to_find_is_found_less_often_than_the_level(method):
    base = RATE if method == "exact" else MEAN
    for looks in (1, 14, 100):
        found = incr.power(base, spec(method=method, looks=looks), lift=0.0, n_control=5000)
        assert 0.0 < found.power < 0.05


@pytest.mark.parametrize("method", ["exact", "asymptotic"])
def test_a_lift_on_the_other_side_is_found_less_often_than_none(method):
    """It still stops the experiment: that side of the boundary is there too."""
    base = RATE if method == "exact" else MEAN
    plan = spec(method=method, alternative="greater")
    none, wrong = (incr.power(base, plan, lift=lift, n_control=20_000) for lift in (0.0, -0.2))
    assert wrong.power < none.power / 100
    assert wrong.n_expected < none.n_expected


def test_a_huge_effect_stops_at_the_first_look_that_can_give_a_verdict():
    found = incr.power(MEAN, spec(looks=10), lift=1e6, n_control=1000)
    assert (found.power, found.n_expected) == (1.0, 200)


def test_a_metric_that_hardly_varies_is_still_planned():
    still = incr.Baseline.mean(1e300, 1e-150)
    assert incr.sample_size(still, spec(), lift=0.1).n_control == 20
    assert incr.power(still, spec(), lift=0.1, n_control=400).power == 1.0


# Fewer than 20 units an arm


def test_a_look_with_fewer_than_twenty_units_an_arm_gives_no_verdict():
    few = incr.power(MEAN, spec(looks=4), lift=0.5, n_control=26)  # only the last has 20
    assert few.power == pytest.approx(special.ndtr(away(0.5, 26) - ends(0.05, 4)[-1]), abs=1e-6)
    assert few.n_expected == 52
    larger = incr.power(MEAN, spec(looks=4), lift=0.5, n_control=260, n_treatment=26)
    assert larger.n_expected == 286  # the smaller arm decides
    size = incr.sample_size(MEAN, spec(), lift=5.0)
    assert (size.n_control, size.n_treatment) == (20, 20)
    with pytest.raises(incr.OutOfRange) as caught:
        incr.power(MEAN, spec(), lift=0.5, n_control=19)
    assert caught.value.field == "n_control"
    counted = incr.power(RATE, spec(method="exact"), lift=8.0, n_control=19)
    assert counted.power > 0.5


def test_when_only_the_last_look_can_stop_the_days_on_average_are_the_most():
    few = incr.power(MEAN, spec(looks=4), lift=0.5, n_control=26, traffic=incr.Traffic.weekly(70))
    assert (few.n_expected, few.days, few.days_expected) == (52, 6, 6)  # 10 a day: day 6
    weeks = incr.power(MEAN, spec(looks=2), lift=0.1, traffic=BENDING, weeks=2)
    assert (weeks.n_total, weeks.days) == (1_035, 14)  # the 1,035 in by day 14 are in on day 14


# The search, and what a plan declares

CASES = {
    "mean": (MEAN, {}, 0.1),
    "a decrease": (MEAN, {"alternative": "less"}, -0.1),
    "guardrail": (
        MEAN,
        {"metric": incr.mean("y", role="guardrail", better="higher", margin_lift=0.05)},
        0.01,
    ),
    "conversion": (RATE, {"metric": incr.conversion("y")}, 0.2),
    "exact": (RATE, {"method": "exact"}, 0.2),
    "exact, one side": (RATE, {"method": "exact", "alternative": "less"}, -0.3),
    "exact, a margin": (
        incr.Baseline.conversion(0.6),
        {
            "method": "exact",
            "metric": incr.conversion("y", role="guardrail", better="higher", margin_lift=0.1),
        },
        0.0,
    ),
}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES)
def test_a_size_is_the_first_with_the_power_and_finds_its_lift(case):
    base, given, lift = case
    plan = spec(**given)
    size = incr.sample_size(base, plan, lift=lift)
    fewer = incr.power(base, plan, lift=lift, n_treatment=size.n_treatment - 1)
    assert fewer.power < 0.8 <= size.power
    found = incr.mde(base, plan, n_control=size.n_control, n_treatment=size.n_treatment)
    assert found.lift == pytest.approx(lift, abs=2e-3)
    assert found.power == pytest.approx(0.8, abs=1e-9)
    assert size.n_expected < size.n_total


def test_skewed_values_in_unequal_arms_need_more_units_and_equal_arms_do_not():
    """All of the smaller arm, and of the larger what a look compares."""
    tenth = {"allocation": {"control": 0.9, "treatment": 0.1}, "scheme": "independent"}
    uneven = spec(design=incr.Randomized(**tenth))
    plain, skewed = (incr.Baseline.mean(10.0, 10.0, skewness=one) for one in (0.0, 2.0))
    few, many = (incr.sample_size(one, uneven, lift=-0.5) for one in (plain, skewed))
    assert (
        many.n_total > 1.3 * few.n_total
        and many.power >= 0.8 > incr.power(skewed, uneven, lift=-0.5, n_control=few.n_control).power
    )
    assert many.sequential.expected_units < many.n_total / 2
    assert not many.notes and many.n_expected < many.n_total
    assert incr.mde(skewed, uneven, n_control=many.n_control).lift == pytest.approx(0.75, abs=0.05)
    # A sure finding stops at the first look with 20 treated, after a tenth of all units.
    still, ten = incr.Baseline.mean(10.0, 0.1, skewness=2.0), spec(looks=10, design=uneven.design)
    sure = incr.power(still, ten, lift=1.0, n_control=1800)
    assert (sure.n_treatment, sure.n_expected) == (200, 200)
    even = [incr.sample_size(one, spec(), lift=-0.5) for one in (plain, skewed)]
    assert even[0].n_total == even[1].n_total


def test_two_looks_at_part_of_an_arm_are_an_integral_over_the_first():
    """Each look knows one over the variance of its gap, and has the boundary of its own units."""
    tenth = {"allocation": {"control": 0.9, "treatment": 0.1}, "scheme": "independent"}
    base, lift = incr.Baseline.mean(10.0, 10.0, skewness=2.0), 0.5
    plan = spec(looks=2, design=incr.Randomized(**tenth))
    found = incr.power(base, plan, lift=lift, n_control=1800)
    skewness = 2 * (0.9 + 0.1 * 1.5**3) / (0.9 + 0.1 * 1.5**2) ** 1.5  # of both arms together
    treated = np.array([100, 200])
    control = [
        optimize.brentq(lambda m, n=n: gap_skewness(skewness, n, m) - 0.04, n, 9 * n)
        for n in treated
    ]
    units, precise = treated + control, 1 / (1.5**2 / treated + 1 / np.array(control))
    assert found.sequential.expected_units == round(units[1])
    squares = (Boundary.tuned(0.05, 1, part).square(0.05) for part in units / units[1])
    (first, last), z = (math.sqrt(float(one)) for one in squares), lift * np.sqrt(precise)
    share = precise[0] / precise[1]

    def missed(one):  # inside at the first look, at `one`, and at the last
        rest = stats.norm(one * math.sqrt(share) + z[1] * (1 - share), math.sqrt(1 - share))
        return stats.norm(z[0]).pdf(one) * (rest.cdf(last) - rest.cdf(-last))

    inside = integrate.quad(missed, -first, first, epsabs=1e-12)[0]
    assert found.power == pytest.approx(1 - inside, rel=1e-6)


def test_a_plan_says_when_it_cannot_know_the_skewness():
    tenth = {"allocation": {"control": 0.9, "treatment": 0.1}, "scheme": "independent"}
    uneven = spec(design=incr.Randomized(**tenth))
    assert [one.code for one in incr.sample_size(MEAN, uneven, lift=0.1).notes] == [
        "skewness_unknown"
    ]
    assert not incr.sample_size(MEAN, spec(), lift=0.1).notes


def test_a_plan_says_what_to_declare():
    planned = spec(looks=7)
    size = incr.sample_size(MEAN, planned, lift=0.1)
    assert size.sequential == incr.Sequential(
        method="asymptotic", expected_units=size.n_total, looks=7
    )
    assert planned.replace(sequential=size.sequential).sequential == size.sequential
    assert "at most" in repr(size) and "on average" in repr(size)
    exact = spec(method="exact", baseline_rate=0.1)
    assert incr.sample_size(RATE, exact, lift=0.2).sequential == exact.sequential


def test_a_conversion_tested_exactly_beside_means_is_sized_by_that_test():
    """The plan for it is still the asymptotic one, narrowest at the units it asks for."""
    mixed = spec(incr.conversion("y", method="exact"), others=[incr.mean("z")])
    size = incr.sample_size(RATE, mixed, metric="y", lift=0.2)
    exact = incr.sample_size(RATE, spec(method="exact"), lift=0.2)
    assert (size.n_total, size.n_expected) == (exact.n_total, exact.n_expected)
    assert size.sequential == incr.Sequential(method="asymptotic", expected_units=size.n_total)


def test_no_look_counts_before_the_units_its_level_needs():
    """At 0.005 that is 40 in each arm, so of two looks at 30 and at 60 only the second does."""
    strict = [
        incr.power(MEAN, spec(alpha=0.005, looks=looks), lift=0.2, n_control=60).power
        for looks in (1, 2)
    ]
    assert strict[0] == pytest.approx(strict[1], rel=1e-9)
    for level, least in ((0.05, 20), (0.005, 40)):
        with pytest.raises(incr.OutOfRange) as caught:
            incr.power(MEAN, spec(alpha=level), lift=0.2, n_control=least - 1)
        assert caught.value.route == f"n_control={least}"


def test_only_the_units_analysed_count_for_the_looks():
    whole = incr.sample_size(MEAN, spec(), lift=0.1)
    half = incr.sample_size(incr.Baseline.mean(10.0, 5.0, eligible=0.5), spec(), lift=0.1)
    assert half.n_control == pytest.approx(2 * whole.n_control, abs=1)
    assert half.sequential.expected_units == pytest.approx(whole.n_total, abs=1)


@pytest.mark.parametrize("method", ["exact", "asymptotic"])
def test_shares_and_the_scale_of_the_metric(method):
    base = RATE if method == "exact" else MEAN
    uneven = {"allocation": {"control": 0.8, "treatment": 0.2}, "scheme": "independent"}
    even = incr.sample_size(base, spec(method=method), lift=0.05)
    far = incr.sample_size(base, spec(method=method, design=incr.Randomized(**uneven)), lift=0.05)
    # The error of a difference grows as 1 / (share * (1 - share)).
    assert far.n_total / even.n_total == pytest.approx(0.25 / 0.16, rel=0.03)
    small = incr.sample_size(incr.Baseline.mean(1e-7, 5e-8), spec(), lift=0.05)
    assert small.n_total == incr.sample_size(MEAN, spec(), lift=0.05).n_total


def test_each_of_several_arms_is_sized_as_alone_at_its_part_of_alpha():
    shares = dict.fromkeys(["control", "t1", "t2", "t3", "t4"], 1)
    design = incr.Randomized(allocation=shares, scheme="independent")
    bought = incr.conversion("y", role="primary", better="higher")
    many = incr.sample_size(RATE, spec(bought, design=design), metric="y", lift=0.1)
    alone = incr.sample_size(RATE, spec(bought, alpha=0.0125), metric="y", lift=0.1)
    assert (many.n_control, many.n_treatment) == (alone.n_control, alone.n_treatment)
    assert many.n_total == 5 * alone.n_treatment
    assert many.sequential == alone.sequential  # tuned to the users of one comparison


def test_more_looks_need_more_units_at_most_never_on_average():
    """Against one test at the end, which is asked for by leaving `sequential=` out."""
    one = incr.sample_size(MEAN, lift=0.1).n_total
    plans = [incr.sample_size(MEAN, spec(looks=looks), lift=0.1) for looks in (1, 4, 14, 100)]
    assert all(plan.n_total > 1.5 * one for plan in plans)
    average = [plan.n_expected for plan in plans]
    assert average == sorted(average, reverse=True)


# Refusals


def test_the_smallest_decrease_is_found_up_to_a_full_loss():
    plan = spec(method="exact", alternative="less")
    found = incr.mde(RATE, plan, n_control=324)
    assert found.lift == pytest.approx(-0.89, abs=0.01)
    with pytest.raises(incr.OutOfRange) as caught:
        incr.mde(RATE, plan, n_control=150)
    assert caught.value.field == "power"


def test_more_looks_than_change_the_size_are_refused_with_a_number_that_works():
    with pytest.raises(incr.OutOfRange) as caught:
        incr.sample_size(MEAN, spec(looks=257), lift=0.1)
    assert caught.value.field == "looks" and "looks=256" in caught.value.route
    assert incr.sample_size(MEAN, spec(looks=256), lift=0.1).power >= 0.8


def test_the_exact_method_keeps_its_digits_up_to_the_most_units_planned():
    """Its evidence is a small difference of sums that grow with the units."""
    sizes = [incr.sample_size(RATE, spec(method="exact"), lift=lift) for lift in (1e-3, 1e-4)]
    assert all(size.power == pytest.approx(0.8, abs=1e-3) for size in sizes)
    # The size grows as one over the squared lift, and a little by its logarithm.
    assert 1.0 < sizes[1].n_total / sizes[0].n_total * 1e-2 < 1.3


def test_segments_are_left_out_together_with_their_column():
    declared = spec(by="land", segments={"land": ["us", "eu"]})
    with pytest.raises(incr.Unsupported) as caught:
        incr.sample_size(MEAN, declared, lift=0.1)
    assert "sequential=" in caught.value.route
    plain = incr.Sequential(method="asymptotic")
    assert incr.sample_size(MEAN, declared.replace(by=None, sequential=plain), lift=0.1).n_total


def test_a_margin_above_the_average_under_looks_has_no_smallest_effect():
    """A look leaves skewed units out, so the power of such a margin is not a curve to search."""
    guard = incr.mean("y", role="guardrail", better="higher", margin_diff=25.0)
    declared = spec(guard, looks=1, design=incr.Randomized(**HALVES))
    baseline = incr.Baseline.mean(20.0, 20.0, skewness=2.0)
    sizes = {"n_control": 50, "n_treatment": 20}
    with pytest.raises(incr.Unsupported) as refused:
        incr.mde(baseline, declared, **sizes, power=0.966)
    assert refused.value.field == "margin_diff"
    assert 0 < incr.power(baseline, declared, **sizes).power < 1
