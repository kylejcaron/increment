"""How many users an interleaved experiment needs: the three calls on a pilot, and their refusals."""

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr


def table(current, new):
    """One row per user and ranker."""
    users = [f"u{i}" for i in range(len(current))]
    return pl.DataFrame(
        {
            "user": users * 2,
            "ranker": ["current"] * len(current) + ["new"] * len(new),
            "clicks": [*current, *new],
        }
    )


def pilot(current, new, metric=None):
    return incr.Baseline.from_data(
        table(current, new),
        incr.mean("clicks") if metric is None else metric,
        unit="user",
        arm="ranker",
        control="current",
        design=incr.Interleaved(),
    )


def clicks(seed, users, gain=1.0):
    """What the two rankers' items earn from the same users, who click more or less."""
    rng = np.random.default_rng(seed)
    activity = rng.gamma(2.0, 1.0, users)
    return rng.poisson(activity), rng.poisson(gain * activity)


CURRENT, NEW = clicks(11, 200, 1.3)
PILOT = pilot(CURRENT, NEW)
YES = incr.conversion("clicks")
# 20 users: 10 yes for current, 12 for new, and 6 whose answers differ.
C_YES = np.array([1] * 10 + [0] * 10)
T_YES = np.array([1] * 8 + [0] * 2 + [1] * 4 + [0] * 6)
VOTES = pilot(C_YES, T_YES, YES)


def raised(users):
    """What a variance measured on that many users is multiplied by."""
    return (users - 1) / stats.chi2.isf(0.8, users - 1)


def noncentral(diff, variance, n, side, alpha=0.05):
    nc = diff * np.sqrt(n / variance)
    if side == "greater":
        return stats.nct.sf(stats.t.isf(alpha, n - 1), n - 1, nc)
    q = stats.t.isf(alpha / 2, n - 1)
    return stats.nct.sf(q, n - 1, nc) + stats.nct.cdf(-q, n - 1, nc)


def counted_variance(current, new, lift):
    """The pilot's own lift taken out, click by click, and `lift` put in; a decrease keeps the
    spread.
    """
    cov = np.cov(new, current)

    def at(one):
        g = (1 + one) * current.mean() / new.mean()
        fewer = g * (1 - g) * new.mean() if g < 1 else 0.0  # each click is kept with chance g
        return g * g * cov[0, 0] + fewer + cov[1, 1] - 2 * g * cov[0, 1]

    return max(at(lift), at(0.0)) * raised(len(current))


@pytest.mark.parametrize("side", ["two-sided", "greater"])
@pytest.mark.parametrize("n", [50, 400])
def test_the_power_of_a_count_is_that_of_the_paired_t_test(side, n):
    plan = incr.power(PILOT, lift=0.15, n_total=n, alternative=side)
    diff = 0.15 * CURRENT.mean()
    variance = counted_variance(CURRENT, NEW, 0.15)
    assert plan.power == pytest.approx(noncentral(diff, variance, n, side), abs=1e-9)
    assert (plan.n_total, plan.lift, plan.alternative, plan.pilot_units) == (n, 0.15, side, 200)
    assert plan.diff == pytest.approx(diff)


@pytest.mark.parametrize("lift", [0.3, -0.2])
def test_the_power_of_a_yes_or_no_counts_the_users_whose_answers_differ(lift):
    n = 80
    diff = lift * 0.5  # current: 10 of 20
    changing = 6 / 20 + abs(diff - (12 - 10) / 20)
    variance = (min(1.0, changing) - diff**2) * raised(20)
    plan = incr.power(VOTES, lift=lift, n_total=n)
    assert plan.power == pytest.approx(noncentral(diff, variance, n, "two-sided"), abs=1e-9)


@pytest.mark.parametrize(("base", "lift"), [(PILOT, 0.1), (PILOT, -0.1), (VOTES, 0.4)])
def test_the_size_is_the_first_with_the_power(base, lift):
    n = incr.sample_size(base, lift=lift).n_total
    assert incr.power(base, lift=lift, n_total=n).power >= 0.8
    assert incr.power(base, lift=lift, n_total=n - 1).power < 0.8


@pytest.mark.parametrize(("base", "side"), [(PILOT, "two-sided"), (PILOT, "less"), (VOTES, "less")])
def test_the_smallest_lift_and_the_size_invert_each_other(base, side):
    found = incr.mde(base, n_total=1000, alternative=side)
    assert (found.lift < 0) == (side == "less") and found.power == pytest.approx(0.8)
    assert incr.sample_size(base, lift=found.lift, alternative=side).n_total == 1000
    assert incr.sample_size(base, lift=0.99 * found.lift, alternative=side).n_total > 1000


def test_a_difference_in_clicks_is_the_lift_it_makes():
    by_diff = incr.sample_size(PILOT, diff=0.3)
    by_lift = incr.sample_size(PILOT, lift=0.3 / CURRENT.mean())
    assert (by_diff.n_total, by_diff.diff) == (by_lift.n_total, pytest.approx(0.3))


def test_a_spec_shares_alpha_between_primaries():
    spec = incr.Spec(
        design=incr.Interleaved(),
        metrics=[incr.mean("clicks", role="primary"), incr.mean("views", role="primary")],
    )
    shared = incr.sample_size(PILOT, spec, metric="clicks", lift=0.1)
    assert shared.alpha == pytest.approx(0.025)
    assert shared == incr.sample_size(PILOT, lift=0.1, alpha=0.025)


def test_an_equal_allocation_changes_nothing():
    equal = {"control": 0.5, "treatment": 0.5}
    assert incr.sample_size(PILOT, lift=0.1, allocation=equal) == incr.sample_size(PILOT, lift=0.1)


def test_the_smallest_lift_is_found_where_noise_outgrows_the_farthest_one():
    rng = np.random.default_rng(3)
    heavy = rng.poisson(rng.gamma(0.2, 10.0, 50))  # few of them click, and then a lot
    base = pilot(heavy, rng.binomial(heavy, 0.5) + rng.poisson(0.5, 50))
    assert incr.power(base, lift=1000.0, n_total=20).power < 0.8
    found = incr.mde(base, n_total=20)
    assert found.lift < 1000.0 and found.power == pytest.approx(0.8)


def test_a_small_pilot_is_noted():
    noted = incr.sample_size(pilot(CURRENT[:30], NEW[:30]), lift=0.2)
    assert [note.code for note in noted.notes] == ["small_pilot"]
    same = clicks(13, 2000)
    assert incr.sample_size(pilot(*same), lift=0.2).notes == ()


def typed(**given):
    return incr.sample_size(incr.Baseline.mean(2.0, 1.5), lift=0.1, **given)


def interleaved(metric=None, **given):
    metric = incr.mean("clicks") if metric is None else metric
    return incr.Spec(metrics=[metric], design=incr.Interleaved(), **given)


ONES = np.ones(20, dtype=int)


@pytest.mark.parametrize(
    ("ask", "code", "field"),
    [
        (lambda: typed(spec=interleaved()), "conflicting_option", "baseline"),
        (
            lambda: incr.sample_size(
                PILOT,
                incr.Spec(metrics=[incr.mean("clicks")], design=incr.Randomized()),
                lift=0.1,
            ),
            "conflicting_option",
            "design",
        ),
        (lambda: incr.power(PILOT, lift=0.1, n_control=100), "unsupported", "n_control"),
        (lambda: incr.mde(PILOT, n_treatment=100), "unsupported", "n_treatment"),
        (
            lambda: incr.sample_size(
                PILOT, lift=0.1, allocation={"control": 0.8, "treatment": 0.2}
            ),
            "unsupported",
            "allocation",
        ),
        (lambda: pilot(1.5 * CURRENT, NEW), "out_of_range", "data"),
        (lambda: pilot(CURRENT[:9], NEW[:9]), "out_of_range", "data"),
        (lambda: pilot(0 * ONES, ONES * np.arange(20)), "out_of_range", "data"),
        (lambda: pilot(ONES * np.arange(20), 0 * ONES), "out_of_range", "data"),
        (lambda: pilot(CURRENT, CURRENT + 1), "out_of_range", "data"),
        (
            lambda: incr.sample_size(PILOT, interleaved(incr.mean("clicks", cap=3.0)), lift=0.1),
            "conflicting_option",
            "baseline",
        ),
        (lambda: incr.sample_size(PILOT, lift=0.0), "conflicting_option", "lift"),
        (
            lambda: incr.sample_size(PILOT, lift=-0.1, alternative="greater"),
            "conflicting_option",
            "lift",
        ),
        (lambda: incr.sample_size(PILOT, lift=1e-12), "out_of_range", "lift"),
        (lambda: incr.sample_size(VOTES, lift=1.5), "out_of_range", "lift"),
        (lambda: incr.sample_size(PILOT, diff=-99.0), "out_of_range", "diff"),
        (lambda: incr.sample_size(PILOT, diff=1e300), "out_of_range", "diff"),
        (lambda: incr.mde(PILOT, n_total=1000, power=0.04), "out_of_range", "power"),
        (lambda: incr.mde(VOTES, n_total=4), "out_of_range", "power"),
    ],
)
def test_what_cannot_be_sized_is_refused_with_a_route(ask, code, field):
    with pytest.raises(incr.IncrementError) as raised:
        ask()
    assert (raised.value.code, raised.value.field) == (code, field)
    assert raised.value.route


@pytest.mark.parametrize(
    ("ask", "route"),
    [
        (lambda: typed(spec=interleaved(incr.mean("views"))), "incr.mean('views')"),
        (lambda: incr.mde(PILOT), "n_total="),
        (lambda: incr.power(PILOT, lift=0.1), "n_total="),
    ],
)
def test_a_refusal_is_routed_to_what_this_design_takes(ask, route):
    with pytest.raises(incr.IncrementError) as raised:
        ask()
    assert route in raised.value.route and "n_control" not in raised.value.route


# The planned lifts are small: an increase is planned as multiplying each user's clicks, which is
# more noise than the clicks added one by one that are simulated here.
@pytest.mark.slow
@pytest.mark.parametrize(("won", "lift"), [(1.0, 0.05), (1.5, 0.08)], ids=["equal", "had a winner"])
def test_the_planned_power_is_the_share_of_experiments_that_find_the_lift(won, lift):
    plan = incr.sample_size(pilot(*clicks(14, 200_000, won)), lift=lift)
    rng, found, rounds = np.random.default_rng(12), 0, 100
    for _ in range(rounds):  # 20,000 experiments, 200 at a time
        activity = rng.gamma(2.0, 1.0, (200, plan.n_total))
        gaps = rng.poisson((1 + lift) * activity) - rng.poisson(activity)
        t = gaps.mean(1) / (gaps.std(1, ddof=1) / np.sqrt(plan.n_total))
        found += int((np.abs(t) > stats.t.isf(0.025, plan.n_total - 1)).sum())
    assert found / (200 * rounds) == pytest.approx(plan.power, abs=0.02)
