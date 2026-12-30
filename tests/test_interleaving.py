"""What a user notices of an interleaved experiment: its numbers, its check and its refusals."""

import math

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr

RNG = np.random.default_rng(5)
N = 80
BOTH = RNG.poisson(1.0, N)  # what a user clicks whoever ranks
CURRENT = BOTH + RNG.poisson(1.0, N)
NEW = BOTH + RNG.poisson(1.3, N)


def close(value):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


def table(current=CURRENT, new=NEW):
    """One row per user and ranker."""
    users = [f"u{i}" for i in range(len(current))]
    return pl.DataFrame(
        {
            "user": users * 2,
            "ranker": ["current"] * len(current) + ["new"] * len(new),
            "clicks": [*current, *new],
            "any": [*(current > 0), *(new > 0)],
        }
    )


def analyze(data=None, metrics=None, design=None, **given):
    names = {"unit": "user", "arm": "ranker", "control": "current"} | given
    design = incr.Interleaved() if design is None else design
    data = table() if data is None else data
    metrics = [incr.mean("clicks")] if metrics is None else metrics
    return incr.analyze(data, design=design, metrics=metrics, **names)


def test_a_count_is_compared_within_each_user():
    mixed = table().sample(fraction=1.0, shuffle=True, seed=1)
    found = stats.ttest_rel(NEW, CURRENT)
    for result in (analyze(), analyze(mixed)):
        row = result.row(metric="clicks")
        assert (row.arm, row.n_control, row.n_treatment) == ("new", N, N)
        assert (row.control, row.treatment) == close((CURRENT.mean(), NEW.mean()))
        assert (row.diff, row.diff_se) == close(((NEW - CURRENT).mean(), stats.sem(NEW - CURRENT)))
        assert (row.diff_lower, row.diff_upper) == close(tuple(found.confidence_interval(0.95)))
        assert row.p_value == close(found.pvalue)


def test_the_lift_of_a_count_is_what_the_joint_error_of_both_rankers_leaves():
    row = analyze().row(metric="clicks")
    t, c, q = NEW.mean(), CURRENT.mean(), stats.t.isf(0.025, N - 1)
    (vt, vtc), (_, vc) = np.cov(NEW, CURRENT) / N
    assert (row.method, row.lift) == ("fieller", close(t / c - 1))
    for end in (row.lift_lower, row.lift_upper):  # t - (1 + end) c is just rejected
        ratio = 1 + end
        assert abs(t - ratio * c) / math.sqrt(vt - 2 * ratio * vtc + ratio**2 * vc) == close(q)


@pytest.mark.parametrize(
    "picks", [{"current": 5}, {"current": 5, "new": -1}, {"current": 5, "new": 2.5}, [5, 5]]
)
def test_first_picks_that_are_not_two_counts_are_refused(picks):
    with pytest.raises(incr.InvalidArgument) as raised:
        incr.Interleaved(first_picks=picks)
    assert (raised.value.code, raised.value.field) == ("invalid_option", "first_picks")
    assert "first_picks={" in raised.value.route


def codes(result):
    return {note.code for note in result.notes}


@pytest.mark.parametrize("side", ["two-sided", "greater", "less"])
def test_a_yes_or_no_is_compared_like_a_count_of_nought_or_one(side):
    row = analyze(metrics=[incr.conversion("any")], alternative=side).row(metric="any")
    new, current = (NEW > 0).astype(float), (CURRENT > 0).astype(float)
    assert row.p_value == close(stats.ttest_rel(new, current, alternative=side).pvalue)
    assert (row.control, row.treatment) == close((current.mean(), new.mean()))
    assert (row.successes_control, row.successes_treatment) == (current.sum(), new.sum())
    assert row.lift == close(new.mean() / current.mean() - 1)


def test_a_yes_or_no_on_which_few_users_differ_is_noted():
    few = analyze(metrics=[incr.conversion("any")])  # 9 of the 80 users differ
    assert "approximate_t" in codes(few)
    many = table(new=np.where(np.arange(N) < 30, 1 - (CURRENT > 0), NEW))  # 30 or more differ
    assert "approximate_t" not in codes(analyze(many, metrics=[incr.conversion("any")]))


@pytest.mark.parametrize("side", ["greater", "less"])
def test_one_side_of_a_count_is_tested_when_asked(side):
    row = analyze(alternative=side).row(metric="clicks")
    assert row.p_value == close(stats.ttest_rel(NEW, CURRENT, alternative=side).pvalue)


def test_a_control_that_earned_nothing_has_no_lift_and_is_tested_on_the_difference():
    row = analyze(table(current=np.zeros(N, dtype=int))).row(metric="clicks")
    assert (row.lift, row.reason) == (None, "nonpositive_mean")
    assert (row.diff, row.p_value) == close((NEW.mean(), stats.ttest_1samp(NEW, 0).pvalue))


def test_one_user_is_too_few():
    assert analyze(table(CURRENT[:1], NEW[:1])).row(metric="clicks").reason == "too_few_units"


def test_users_who_all_differ_by_the_same_amount_leave_nothing_to_test():
    current = np.array([1, 0, 2, 1, 3])
    row = analyze(table(current, current + 1)).row(metric="clicks")
    assert (row.diff, row.lift) == close((1.0, 1 / 1.4))
    assert (row.p_value, row.reason, row.finding) == (None, "zero_relative_variance", "unavailable")
