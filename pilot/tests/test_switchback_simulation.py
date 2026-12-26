"""Sizing a switchback by simulated studies: exact powers, invariants, searches and refusals."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest
from incr.cells import Test
from incr.errors import IncrError
from incr.switchback import Coin, FixedCount, Paired
from incr.switchback.declare import named
from incr.switchback.estimate import replicates
from incr.switchback.numeric import Exact, split_p
from incr.switchback.planning import grid, search
from incr.switchback.planning import pilot as pilots
from incr.switchback.planning.simulate import Simulation
from incr.switchback.schedule import arrangement, arrangements, unsupported_positions
from incr.switchback.types import Gap, Measure, Panel
from scipy import stats

STEPS = {"washout": 0, "observe": 1}
MANY = Simulation(studies=20_000, seed=3)
Test.__test__ = False  # a type of the core, not a test class


def fixed(treated, periods=3, *, shared=False):
    return named(FixedCount(periods=periods, treated=treated, shared=shared, **STEPS))


def paired(probability=0.5, *, shared=False):
    return named(Paired(probability=probability, shared=shared, **STEPS))


def panel(law, arms, values, kind="mean", **more):
    """A pilot already reduced to periods: arms as codes, values as whole numbers or fractions."""
    arms, cells = np.asarray(arms, np.int8), np.asarray(values, object)
    unit = Fraction(1, 100)
    whole = np.array([int(Fraction(v) / unit) for v in cells.flat], object).reshape(cells.shape)
    outcome = Exact(whole, unit)
    names = tuple(f"u{i:04d}" for i in range(len(arms)))
    return Panel(law, names, arms.shape[1], arms, (Measure("orders", kind, outcome, **more),))


def orders(law):
    """Every order of a cycle as arm codes, each with its chance."""
    if law.paired:
        p = law.probability_ct
        return [((0, 1), p), ((1, 0), 1 - p)]
    names, ways = (law.control, *law.treatments), arrangements(law)
    return [(tuple(map(names.index, arrangement(law, i))), 1 / ways) for i in range(ways)]


def measured(units, cycles, periods=3, treated=2, seed=5):
    """A pilot with real differences between units, cycles and periods, and an effect of 4."""
    rng = np.random.default_rng(seed)
    row = np.arange(periods) < treated
    arms = rng.permuted(np.broadcast_to(row, (units, cycles, periods)), axis=-1).astype(np.int8)
    values = 100 + rng.normal(0, 5, (units, 1, 1)) + rng.normal(0, 3, arms.shape) + 4 * arms
    return arms, np.round(values, 2)


def exact(law, n, outcomes, test, diff):
    """The power of n replicates, by the analysis of every schedule and outcome there can be.

    `outcomes` gives the values a replicate can have under its order, each with its chance.
    """
    power, unusable = dict.fromkeys(law.treatments, 0.0), 0.0
    for chosen in product(orders(law), repeat=n):
        chance = np.prod([one[1] for one in chosen])
        arms = np.array([[one[0]] for one in chosen], np.int8)
        arms = arms.swapaxes(0, 1) if law.shared else arms
        blank = panel(law, arms, np.zeros(arms.shape, int))
        if law.paired:
            first = sum(one[0] == (0, 1) for one in chosen)
            usable = split_p(first, n, law.probability_ct) >= 1e-6
            usable = usable and not (law.shared and first in (0, n))
        else:
            usable = not any(unsupported_positions(blank, arm) for arm in law.treatments)
        unusable += 0 if usable else chance
        if not usable:
            continue
        for drawn in product(*(outcomes(one[0]) for one in chosen)):
            values = np.array([[one[0]] for one in drawn], object).reshape(arms.shape, order="C")
            study = panel(law, arms, values)
            weight = chance * np.prod([one[1] for one in drawn])
            for arm in law.treatments:
                x = [float(v) for v in replicates(study, study.measures[0], arm).contrasts]
                shifted = [v + diff.get(arm, 0.0) for v in x]
                if max(x) > min(x):
                    p = stats.ttest_1samp(shifted, test.null, alternative=test.side).pvalue
                    power[arm] += weight * (p < test.level)
    if len(law.treatments) > 1:  # drawn again, up to 100 times, until every arm is comparable
        usable, unusable = 1 - unusable, unusable**100
        power = {arm: one / usable * (1 - unusable) for arm, one in power.items()}
    return power, unusable


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    ("treated", "test"),
    [
        ({"treatment": 1}, Test(0.3)),
        ({"treatment": 2}, Test(0.2, "less", 1.0, "diff")),
        ({"a": 1, "b": 1}, Test(0.1, "greater")),
    ],
)
def test_the_power_of_a_mean_is_the_share_of_all_schedules_and_samples(treated, test, shared):
    law = fixed(treated, shared=shared)
    rows = [[0, 1, 5], [2, 2, 3]]
    totals = np.array(rows, object)[:, None, :]
    if shared:  # blocks of two units, whose mean is a row
        totals = np.array([rows, rows], object) + np.array([4, -4], object)[:, None, None]
    size = totals.shape[:2]
    pilot = pilots.Pilot(law, *size, totals=Exact(totals, Fraction(1)))
    diff = {arm: (-2.0 if test.side == "less" else 2.0) + i for i, arm in enumerate(treated)}
    truth, unusable = exact(law, 3, lambda _: [(row, 0.5) for row in rows], test, diff)
    design = (2, 3) if shared else (3, 1)
    (found,) = grid.power(pilot, test, diff, [design], MANY)
    for arm, one in found.arms.items():
        assert one.lower <= truth[arm] <= one.upper
        assert 0.02 < truth[arm] < 0.98
    assert found.unusable == pytest.approx(unusable, abs=0.015)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("law", [fixed({"treatment": 1}), paired(0.3)], ids=["fixed", "paired"])
def test_the_power_of_a_conversion_is_the_share_of_all_schedules_and_outcomes(law, shared):
    law = paired(0.3, shared=shared) if law.paired else fixed({"treatment": 1}, shared=shared)
    rate, diff, test = 0.2, {"treatment": 0.5}, Test(0.3, null=0.4, scale="diff")

    def outcomes(order):
        chances = [rate + (diff["treatment"] if code else 0.0) for code in order]
        for hits in product((0, 1), repeat=len(order)):
            yield hits, np.prod([c if h else 1 - c for h, c in zip(hits, chances, strict=True)])

    truth, unusable = exact(law, 3, outcomes, test, {})
    pilot = pilots.rate(law, 1 if shared else 3, 3, rate)
    (found,) = grid.power(pilot, test, diff, [(1, 3) if shared else (3, 1)], MANY)
    assert found.power_lower <= truth["treatment"] <= found.power_upper
    assert found.unusable == pytest.approx(unusable, abs=0.015)


def test_five_blocks_with_one_control_period_are_rarely_usable():
    # 120 of the 5**5 schedules have control once at every position; a large effect is always found.
    law = fixed({"treatment": 4}, periods=5, shared=True)
    totals = np.array([[0, 1, 2, 1, 0], [1, 0, 0, 2, 1]], object)[None]
    pilot = pilots.Pilot(law, 1, 2, totals=Exact(totals, Fraction(1)))
    (found,) = grid.power(pilot, Test(0.05), {"treatment": 1e6}, [(1, 5)], MANY)
    assert found.power_lower <= 120 / 3125 <= found.power_upper
    assert found.power == pytest.approx(1 - found.unusable)


def test_a_pilot_is_read_without_its_effects():
    arms, values = measured(4, 6)
    law = fixed({"treatment": 2})
    study = panel(law, arms, values.round(0).astype(int))
    pilot = pilots.untreated(study)
    rest = Panel(law, study.units, 6, arms, (Measure("orders", "mean", pilot.totals),))
    left = replicates(rest, rest.measures[0], "treatment").contrasts
    assert float(sum(left)) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_array_equal(
        np.array(pilot.totals.floats()).reshape(arms.shape)[arms == 0], values.round(0)[arms == 0]
    )


def test_the_untreated_rate_weights_both_positions_alike():
    arms = [[[0, 1], [0, 1], [1, 0]], [[0, 1], [0, 1], [0, 1]]]
    hits = [[[1, 1], [0, 1], [0, 0]], [[1, 0], [1, 1], [0, 0]]]
    study = panel(paired(0.75), arms, hits, "conversion")
    # First: 3 of 5 convert, weight 0.25; second: 0 of 1, weight 0.75.
    assert pilots.untreated(study).rate == pytest.approx(0.75 / (5 * 0.25 + 0.75))
    counted = panel(
        fixed({"treatment": 1}, 2 + 1), [[[0, 0, 1], [1, 0, 0]]], [[[1, 0, 1], [0, 1, 1]]]
    )
    counted = panel(counted.law, counted.arms, [[[1, 0, 1], [0, 1, 1]]], "conversion")
    assert pilots.untreated(counted).rate == 3 / 4


@pytest.mark.parametrize("change", ["offset", "scale", "unit_offsets"])
def test_the_power_does_not_depend_on_the_level_or_the_unit_of_measurement(change):
    law, test, sizes = fixed({"treatment": 2}), Test(0.05), [(5, 6), (9, 2)]
    arms, values = measured(4, 6)
    cents = np.array([Fraction(round(v * 100), 100) for v in values.flat], object)
    cents, factor = cents.reshape(arms.shape), 1
    if change == "offset":
        cents = cents + 2**60
    elif change == "unit_offsets":
        cents = cents + np.array([0, 10**9, 7, 3], object)[:, None, None]
    else:
        factor = 2**30
    pilot = pilots.untreated(panel(law, arms, values.round(2)))
    moved = pilots.untreated(panel(law, arms, cents * factor))
    found = grid.power(pilot, test, {"treatment": 2.0}, sizes, Simulation(600))
    again = grid.power(moved, test, {"treatment": 2.0 * factor}, sizes, Simulation(600))
    assert [one.power for one in found] == pytest.approx([one.power for one in again], abs=0.01)
    assert 0.1 < found[0].power < 0.99


def test_replicates_that_all_agree_are_no_evidence():
    law = fixed({"treatment": 2}, 4)
    totals = Exact(np.full((3, 2, 4), 7, object), Fraction(1, 10))
    pilot = pilots.Pilot(law, 3, 2, totals=totals)
    (found,) = grid.power(pilot, Test(0.05), {"treatment": 0.1}, [(8, 2)], Simulation(200))
    assert found.power == 0.0
    assert found.arms["treatment"].flat == round(200 * (1 - found.unusable))


def test_an_effect_at_the_null_is_found_at_the_level_under_unequal_orders():
    test, pilot = Test(0.1, null=0.5, scale="diff"), pilots.rate(paired(0.3), 3, 3, 0.2)
    (found,) = grid.power(pilot, test, {"treatment": 0.5}, [(30, 3)], MANY)
    assert found.power == pytest.approx(0.1, abs=0.02)


@pytest.mark.parametrize(("side", "diff"), [("less", 5.0), ("greater", -5.0)])
def test_a_one_sided_test_finds_nothing_on_the_other_side(side, diff):
    pilot = pilots.untreated(panel(fixed({"treatment": 2}), *measured(6, 4)))
    (found,) = grid.power(pilot, Test(0.05, side), {"treatment": diff}, [(9, 4)], Simulation(500))
    assert found.power == 0.0


def test_a_seed_gives_one_answer_and_more_studies_narrower_limits():
    arms, values = measured(6, 4)
    pilot = pilots.untreated(panel(fixed({"treatment": 2}), arms, values))
    ask = (pilot, Test(0.05), {"treatment": 2.0}, [(6, 4)])
    (one,), (same,), (other,), (more,) = (
        grid.power(*ask, Simulation(*given)) for given in ((500, 1), (500, 1), (500, 2), (5000, 1))
    )
    assert one == same != other
    assert more.power_upper - more.power_lower < one.power_upper - one.power_lower


def test_the_size_found_reaches_the_target_and_a_clearly_smaller_one_does_not():
    arms, values = measured(8, 4)
    law, test, diff = fixed({"treatment": 2}), Test(0.05), {"treatment": 1.0}
    pilot = pilots.untreated(panel(law, arms, values))
    found = search.size(pilot, test, diff, 0.8, Simulation(), cycles=4)
    assert (found.reason, found.cycles) == (None, 4)
    assert found.power_lower >= 0.8
    smaller = int(found.units * 0.8)
    fresh = grid.power(pilot, test, diff, [(found.units, 4), (smaller, 4)], Simulation(seed=9))
    assert fresh[0].power > 0.78 > fresh[1].power
    longer = search.size(pilot, test, diff, 0.8, Simulation(), units=found.units)
    assert (longer.units, longer.reason) == (found.units, None)
    assert longer.cycles <= 5
    effect = search.effect(pilot, test, 0.8, Simulation(), units=found.units, cycles=4, down=False)
    assert effect.diff["treatment"] == pytest.approx(1.0, rel=0.15)
    below = search.effect(pilot, test, 0.8, Simulation(), units=found.units, cycles=4, down=True)
    assert below.diff["treatment"] == pytest.approx(-1.0, rel=0.15)


def test_the_hardest_arm_decides():
    law = fixed({"a": 1, "b": 2}, 5)
    rng = np.random.default_rng(1)
    arms = rng.permuted(np.broadcast_to([1, 2, 2, 0, 0], (6, 4, 5)), axis=-1)
    pilot = pilots.untreated(panel(law, arms, rng.integers(0, 20, arms.shape)))
    found = search.size(pilot, Test(0.025), {"a": 4.0, "b": 8.0}, 0.8, Simulation(), cycles=4)
    assert found.power == found.arms["a"].power < found.arms["b"].power
    assert found.reason is None


RATE = pilots.rate(paired(shared=True), 3, 4, 0.4)


@pytest.mark.parametrize(
    ("reason", "ask"),
    [
        ("unfavourable_effect", lambda: search.size(RATE, Test(0.05), {"treatment": 0.0}, 0.8, Simulation())),
        ("unfavourable_effect", lambda: search.size(RATE, Test(0.05, "less"), {"treatment": 0.1}, 0.8, Simulation())),
        ("search_limit", lambda: search.size(RATE, Test(0.05), {"treatment": 0.02}, 0.8, Simulation())),
        ("no_effect_in_range", lambda: search.effect(pilots.rate(paired(), 3, 4, 1.0), Test(0.05), 0.8, Simulation(), units=9, cycles=4, down=False)),
        ("search_limit", lambda: search.effect(pilots.rate(paired(), 3, 4, 0.9), Test(0.01), 0.8, Simulation(), units=5, cycles=2, down=False)),
    ],
)  # fmt: skip
def test_a_search_without_an_answer_says_why(reason, ask):
    found = ask()
    assert found.reason == reason
    assert found.power is None
    assert (found.limit is not None) == (reason == "search_limit")


def test_a_decimal_rate_and_effect_may_add_up_to_one():
    pilot = pilots.rate(fixed({"treatment": 1}), 3, 4, 0.1)
    (found,) = grid.power(pilot, Test(0.05), {"treatment": 0.9}, [(12, 4)], Simulation(200))
    assert found.power > 0.9


def _refused(law, *, kind="mean", **more):
    codes = [[*range(len(law.treatments) + 1), *[0] * 9][: law.periods]] * 2
    arms = [codes, [row[::-1] for row in codes]]
    return lambda: pilots.untreated(panel(law, arms, np.ones(np.shape(arms), int), kind, **more))


def _power(diff, units):
    pilot = pilots.rate(fixed({"treatment": 1}), 3, 4, 0.4)
    return lambda: grid.power(pilot, Test(0.05), {"treatment": diff}, [(units, 100)], Simulation())


MEAN = fixed({"treatment": 1})
HOLE = {"unobserved": {"treatment": Gap(1, 0, 0, 0, 0)}}


@pytest.mark.parametrize(
    ("code", "field", "ask"),
    [
        ("unsupported", "simulate", _refused(paired())),
        ("unsupported", "simulate", _refused(named(Coin(probability=0.5, shared=False, **STEPS)))),
        ("unsupported", "metric", _refused(MEAN, kind="ratio")),
        ("unsupported", "covariate", _refused(MEAN, covariate="forecast")),
        ("missing_values", "metric", _refused(MEAN, **HOLE)),
        ("unsupported_schedule", "data", _refused(fixed({"a": 1, "b": 1}, 4))),
        ("out_of_range", "rate", lambda: pilots.rate(MEAN, 3, 4, 1.5)),
        ("out_of_range", "diff", _power(0.7, 4)),
        ("out_of_range", "units", _power(0.1, 1000)),
        ("invalid_option", "studies", lambda: Simulation(studies=1.5)),
        ("out_of_range", "studies", lambda: Simulation(studies=0)),
        ("out_of_range", "seed", lambda: Simulation(seed=-1)),
    ],
)
def test_a_refusal_names_the_way_that_works(code, field, ask):
    with pytest.raises(IncrError) as caught:
        ask()
    assert (caught.value.code, caught.value.field) == (code, field)
    assert caught.value.route


def test_a_total_past_the_floats_is_refused():
    law = fixed({"treatment": 1})
    arms = [[[0, 1, 0], [1, 0, 0], [0, 0, 1]]] * 2
    with pytest.raises(IncrError) as caught:
        pilots.untreated(panel(law, arms, np.full((2, 3, 3), 10**400, object)))
    assert caught.value.code == "not_representable"
