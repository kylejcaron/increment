"""Sizing a switchback, and the chance that a schedule cannot be analysed."""

import itertools
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment.switchback import Baseline, Coin, FixedCount, Paired, draw, unusable_chance

ONE = {"washout": 0, "observe": 1}
SHARED, OWN = {"shared": True, **ONE}, {"shared": False, **ONE}
COIN = Baseline.windows(Coin(probability=0.5, **OWN), 2.0, mean_control=20.0)
ROSTER = Baseline.windows(Coin(probability=0.5, **SHARED), 2.0)
TWO = Baseline.windows(Coin(probability={"a": 0.3, "b": 0.2}, **OWN), {"a": 2.0, "b": 3.0})
UNITS = Baseline.orders(Paired(probability=0.5, **OWN), 4.0, cycles=6)
BLOCKS = Baseline.orders(Paired(probability=0.8, **SHARED), 4.0)
BLOCK_LAW = Paired(probability=0.5, **SHARED)
SKEW = Baseline.orders(Paired(probability=0.3, **OWN), 4.0, cycles=6)
RATE = Baseline.conversion(FixedCount(periods=4, treated={"t": 2}, **OWN), 0.2)
ARMS = Baseline.conversion(FixedCount(periods=4, treated={"a": 1, "b": 2}, **OWN), 0.2)


# Power, by hand


def test_power_of_paired_orders_is_the_t_tests():
    plan = incr.power(UNITS, diff=2.0, units=20, cycles=6)
    away, beyond = 2.0 / (4.0 / math.sqrt(20)), stats.t.isf(0.025, 19)
    by_hand = stats.nct.sf(beyond, 19, away) + stats.nct.cdf(-beyond, 19, away)
    assert plan.power == pytest.approx(by_hand, rel=1e-9)
    assert (plan.se, plan.df) == (pytest.approx(4.0 / math.sqrt(20)), 19)


@pytest.mark.parametrize(("law", "cycles"), [(SHARED, 1), (OWN, 6)])
def test_an_uneven_law_adds_the_spread_of_its_weights(law, cycles):
    # A cycle weighs 1 / (2 p) or 1 / (2 (1 - p)), so its weight varies by p (1 - p) (gap)².
    gap = 0.5 / 0.2 - 0.5 / 0.8
    variance = 4.0**2 + 3.0**2 * 0.8 * 0.2 * gap**2 / cycles
    given = {} if law["shared"] else {"cycles": cycles}
    base = Baseline.orders(Paired(probability=0.8, **law), 4.0, **given)
    size = {"cycles": 50} if law["shared"] else {"units": 50, "cycles": cycles}
    assert incr.power(base, diff=3.0, **size).se == pytest.approx(math.sqrt(variance / 50))


def _contrast(law, order, arm, values):
    """One cycle's treated less control, weighted by the inverse chance of its order."""
    treated, control = (
        [value for code, value in zip(order, values, strict=True) if code == one]
        for one in (arm, 0)
    )
    found = sum(treated) / len(treated) - sum(control) / len(control)
    if isinstance(law, Paired):
        found /= 2 * (law.probability if order[0] == 0 else 1 - law.probability)
    return found


@pytest.mark.parametrize(
    "law",
    [
        Paired(probability=0.7, **OWN),
        FixedCount(periods=3, treated={"t": 1}, **OWN),
        FixedCount(periods=4, treated={"a": 1, "b": 2}, **OWN),
    ],
)
def test_the_noise_of_a_conversion_is_that_of_every_outcome(law):
    rate, effect = 0.2, {1: 0.1, 2: 0.3}
    plan = incr.power(
        Baseline.conversion(law, rate),
        diff={"a": 0.1, "b": 0.3} if "b" in getattr(law, "treated", {}) else 0.1,
        units=9,
        cycles=5,
    )
    for code, one in enumerate(plan.arms.values() or [plan], 1):
        moments = [0.0, 0.0]
        for order, chance in _orders(law).items():
            rates = [rate + effect.get(arm, 0.0) for arm in order]
            for values in itertools.product((0, 1), repeat=len(order)):
                of = [q if value else 1 - q for q, value in zip(rates, values, strict=True)]
                found = _contrast(law, order, code, values)
                for power in (1, 2):
                    moments[power - 1] += chance * math.prod(of) * found**power
        assert moments[0] == pytest.approx(effect[code])
        variance = moments[1] - moments[0] ** 2
        assert one.se == pytest.approx(math.sqrt(variance / 5 / 9), rel=1e-12)


def test_units_on_one_schedule_average_their_conversions():
    law = FixedCount(periods=4, treated={"t": 2}, **SHARED)
    one, ten = (
        incr.power(Baseline.conversion(law, 0.2, units=units), diff=0.1, cycles=40).se
        for units in (1, 10)
    )
    assert ten == pytest.approx(one / math.sqrt(10), rel=1e-12)


def test_power_of_a_coin_uses_the_expected_windows():
    base = Baseline.windows(Coin(probability=0.4, **OWN), 2.0, sd_treated=3.0, mean_control=20.0)
    kept = sum(math.comb(5, k) * 0.4**k * 0.6 ** (5 - k) for k in (2, 3))
    usable = 1 - (1 - kept) ** 4
    series = 4 * kept / usable  # units with two windows of each arm, when any has
    treated, control = 3.0**2 / 2.0, 2.0**2 / 3.0  # of an arm's mean over its 2 or 3 windows
    df = series * (treated + control) ** 2 / (treated**2 / 1 + control**2 / 2)
    away = 5.0 / math.sqrt((treated + control) / series) - stats.t.isf(0.025, df)
    plan = incr.power(base, diff=5.0, units=4, cycles=5)
    assert plan.power == pytest.approx(usable * stats.norm.cdf(away), rel=1e-9)
    assert (plan.df, plan.unusable) == (pytest.approx(df), pytest.approx(1 - usable))
    assert plan.lift == 5.0 / 20.0


def test_power_includes_that_a_shared_schedule_is_usable():
    # Of seven blocks one must run each order, which all but 2 of 128 draws do; 6 is the fewest
    # blocks whose smallest p, 2 / (2**6 - 2), is below 0.05, and at 2 blocks it is 1.
    plan = incr.power(Baseline.orders(BLOCK_LAW, 4.0), diff=1e6, cycles=7)
    assert (plan.unusable, plan.power) == (pytest.approx(1 / 64), pytest.approx(63 / 64))
    two = incr.power(Baseline.orders(BLOCK_LAW, 4.0), diff=1e6, cycles=2)
    assert two.power == 0.0 and two.notes[0].details["cycles"] == 6
    assert incr.power(ROSTER, diff=1e6, cycles=4).power == pytest.approx(6 / 16)
    # Units with schedules of their own have the chance beside a power that leaves it out.
    apart = incr.power(UNITS, diff=1.0, units=500, cycles=6)
    known = stats.nct.sf(stats.t.isf(0.025, 499), 499, 1.0 / (4.0 / math.sqrt(500)))
    assert apart.unusable > 1e-7
    assert apart.power == pytest.approx(known, rel=1e-9)


def _any_size():
    """Paired orders at 0.5 from a pilot of several cycles, so that any number of cycles can be asked."""
    schedule, frame = _pilot(Paired(probability=0.5, **OWN), 40, 6)
    return incr.Baseline.from_data(frame, incr.mean("y"), design=schedule)


def test_a_size_too_small_for_any_schedule_to_reach_the_level_has_no_power():
    base = _any_size()
    plan = incr.power(base, diff=50.0, units=4, cycles=1)  # smallest p 1/8
    assert (plan.power, plan.reason) == (0.0, None)
    (note,) = [n for n in plan.notes if n.code == "too_few_schedules"]
    assert note.details == {"probability": None, "units": None, "cycles": 2}
    assert incr.sample_size(base, diff=50.0, units=4).cycles == 2  # 1/128
    assert incr.sample_size(base, diff=50.0, units=5).cycles == 2  # 1/512
    assert incr.sample_size(base, diff=50.0, cycles=1).units == 6  # 2**-5 is the first below 0.05
    assert incr.power(base, diff=50.0, units=6, cycles=1).power > 0.8
    assert incr.mde(base, units=4, cycles=1).reason == "too_few_schedules"
    uneven = Baseline.orders(Paired(probability=0.8, **OWN), 4.0, cycles=1)
    assert incr.power(uneven, diff=50.0, units=4, cycles=1).power > 0.0  # 0.8 * 0.2**3


def test_two_units_plan_by_the_law_alone_and_advise_a_third():
    """Only the law's smallest p-value sets power 0: 2 / 2**2 at one cycle, 2 / 2**12 at six. Two
    units always carry the caution with the advice of a third."""
    base = _any_size()
    flat = incr.power(base, diff=50.0, units=2, cycles=1)
    assert flat.power == 0.0
    (note,) = [n for n in flat.notes if n.code == "too_few_schedules"]
    assert note.details == {"probability": None, "units": 3, "cycles": 2}  # 3 x 2: 2/64
    six = incr.power(base, diff=50.0, units=2, cycles=6)
    assert six.power > 0.0
    (note,) = [n for n in six.notes if n.code == "too_few_schedules"]
    assert note.details == {"probability": None, "units": 3, "cycles": None}
    assert incr.sample_size(base, diff=50.0, units=2).cycles >= 3  # 2 x 2 is 2/16; 2 x 3 is 2/64


@pytest.mark.parametrize(
    ("base", "size", "probability"),
    [
        (BLOCKS, {"cycles": 20}, 0.5),  # shared at 0.8: every size
        (SKEW, {"units": 9, "cycles": 6}, 0.5),  # own orders at 0.3: every size
        (RATE, {"units": 9, "cycles": 6}, None),  # a fixed count: below 20 units
        (RATE, {"units": 20, "cycles": 6}, "none"),
        (Baseline.orders(BLOCK_LAW, 4.0), {"cycles": 12}, None),  # shared at 0.5: below 20 blocks
        (Baseline.orders(BLOCK_LAW, 4.0), {"cycles": 20}, "none"),
        (UNITS, {"units": 6, "cycles": 6}, "none"),  # own orders at 0.5: from 6 units on
        (UNITS, {"units": 5, "cycles": 6}, None),  # both tests must reject: fewer find less
        (ARMS, {"units": 4, "cycles": 2}, None),  # several arms: every size
        (ARMS, {"units": 30, "cycles": 6}, None),
    ],
)
def test_a_plan_says_where_its_power_was_measured_away_from_the_tests(base, size, probability):
    plan = incr.power(base, diff=0.1 if base in (RATE, ARMS) else 1.0, **size)
    assert plan.power > 0
    notes = [n for n in plan.notes if n.code == "power_off_test"]
    assert [n.details["probability"] for n in notes] == (
        [] if probability == "none" else [probability]
    )
    # What a note sends the reader to is a section of the guide.
    guide = (Path(__file__).parents[1] / "docs/guides/switchbacks.md").read_text(encoding="utf-8")
    assert all(f"**{note.message.split(chr(34))[1]}**" in guide for note in notes)


@pytest.mark.parametrize(
    ("units", "side", "runs_at", "noted"),
    [
        (6, "two-sided", 2 / 64, True),  # p-values come in steps of 2 / 2**6
        (5, "greater", 1 / 32, True),  # one side, steps of 1 / 2**5
        (8, "two-sided", 12 / 256, True),  # 6 steps of 2 / 2**8; still 0.044 high
        (9, "two-sided", 12 / 256, False),  # 12 steps of 2 / 2**9; past 8 draws the gap is small
    ],
)
def test_a_plan_of_few_draws_is_at_the_level_its_schedules_can_give(units, side, runs_at, noted):
    base = Baseline.orders(Paired(probability=0.5, **OWN), 4.0, cycles=1)
    plan = incr.power(base, diff=6.0, units=units, cycles=1, alternative=side)
    away, df = 6.0 / (4.0 / math.sqrt(units)), units - 1
    if side == "greater":
        by_hand = stats.nct.sf(stats.t.isf(runs_at, df), df, away)
    else:
        beyond = stats.t.isf(runs_at / 2, df)
        by_hand = stats.nct.sf(beyond, df, away) + stats.nct.cdf(-beyond, df, away)
    assert plan.power == pytest.approx(by_hand, rel=1e-9)
    assert ("power_off_test" in [note.code for note in plan.notes]) is noted


def test_a_size_is_not_one_that_only_the_unstepped_level_would_give():
    """At 6 units the t test at 0.05 finds 0.83 of the time, at the 2 / 64 that 64 schedules can
    give 0.74: the size for 0.8 is 7."""
    base = Baseline.orders(Paired(probability=0.5, **OWN), 4.0, cycles=1)
    assert incr.sample_size(base, diff=6.0, cycles=1).units == 7


@pytest.mark.slow
def test_several_arms_of_a_fixed_count_are_planned_at_what_their_schedules_reach():
    """With the other arm's places held, arm b's schedules of 6 draws are a few dozen: at 2 periods
    of 2 arrangements, about 24 admitted and 2 / 24 above 0.05, though counting every place of the
    pair alone would give 2 / 62. 12 draws give hundreds."""
    law = FixedCount(periods=4, treated={"b": 1, "c": 2}, **OWN)
    base = Baseline.conversion(law, 0.2)
    assert incr.power(base, diff=0.7, units=3, cycles=2).arms["b"].power == 0.0
    assert incr.mde(base, units=3, cycles=2).arms["b"].reason == "too_few_schedules"
    assert incr.power(base, diff=0.7, units=4, cycles=3).arms["b"].power > 0.5
    found = incr.sample_size(base, diff=0.79, cycles=2)
    assert found.units == 4
    # The analysis of such sizes: arm b has no interval in most schedules at 3 units, in few at 4.
    for units, most in ((3, True), (found.units, False)):
        without = 0
        for seed in range(20):
            names = [f"u{i}" for i in range(units)]
            schedule = draw(law, units=names, cycles=2, seed=seed, control="control")
            frame = schedule.to_frame("polars").with_columns(step=0).drop("arm")
            y = np.random.default_rng(seed).normal(size=len(frame))
            frame = frame.with_columns(y=pl.Series(y))
            rows = incr.analyze(frame, design=schedule, metrics=[incr.mean("y")]).rows
            (row,) = [one for one in rows if one.arm == "b"]
            without += row.reason == "too_few_schedules"
        assert (without > 10) is most, (units, without)


@pytest.mark.slow
def test_the_power_of_several_arms_leaves_out_the_schedules_that_cannot_reject():
    """At a level of 0.016 over 4 units of 2 cycles some schedules of arm b have no p-value that
    low: however large the effect, the power is the share that does, as the analysis finds."""
    law = FixedCount(periods=4, treated={"b": 1, "c": 2}, **OWN)
    schedule, frame = _pilot(law, 40, 2)
    base = incr.Baseline.from_data(frame, incr.mean("y"), design=schedule)
    plan = incr.power(base, diff=1e3, units=4, cycles=2, alpha=0.016).arms["b"]
    rejected = 0
    for seed in range(100):
        run = draw(law, units=["s", "t", "u", "v"], cycles=2, seed=seed, control="control")
        table = run.to_frame("polars").with_columns(step=0)
        noise = np.random.default_rng(seed).normal(size=len(table)) * 0.01
        table = table.with_columns(y=pl.Series(noise) + 50 * (pl.col("arm") == "b"))
        metrics = [incr.mean("y")]
        rows = incr.analyze(table.drop("arm"), design=run, metrics=metrics, alpha=0.032).rows
        rejected += next(row.p_value for row in rows if row.arm == "b") < 0.016
    assert plan.power == pytest.approx(rejected / 100, abs=0.15) and plan.power < 0.8


@pytest.mark.parametrize(
    ("units", "cycles", "rate", "diff", "events"),
    [
        (6, 6, 0.01, 0.15, 0.36),  # 36 x 0.01 with an event in control, 5.8 under treatment
        (10, 1, 0.2, 0.6, 2.0),  # 2 with one in control, 2 without one under treatment
        (12, 7, 0.05, 0.10, None),  # 12.6 with an event under treatment
    ],
)
def test_a_conversion_of_few_expected_events_says_the_test_finds_less(
    units, cycles, rate, diff, events
):
    base = Baseline.conversion(Paired(probability=0.5, **OWN), rate)
    asked = incr.power(base, diff=diff, units=units, cycles=cycles)
    found = [
        incr.mde(base, units=units, cycles=cycles, power=asked.power),
        incr.sample_size(base, diff=diff, cycles=cycles, power=asked.power),
    ]
    for plan in (asked, *found):
        off = [note for note in plan.notes if note.code == "power_off_test"]
        assert len(off) <= 1 and any("events" in n.details for n in off) is (events is not None)
    if events is not None:  # of the effect typed; the searches find their own
        (note,) = [note for note in asked.notes if note.code == "power_off_test"]
        assert note.details["events"] == pytest.approx(events)


# The searches

SEARCHES = [(COIN, {"cycles": 24}), (COIN, {"units": 9}), (ROSTER, {}), (UNITS, {"cycles": 6})]
SEARCHES += [(BLOCKS, {}), (TWO, {"cycles": 30}), (SKEW, {"cycles": 6})]
SEARCHES += [(RATE, {"cycles": 5}), (RATE, {"units": 9})]


@pytest.mark.parametrize(
    ("base", "given", "alternative"),
    [*((*one, "greater") for one in SEARCHES), (*SEARCHES[0], "two-sided")],
)
def test_a_size_is_the_smallest_with_the_power(base, given, alternative):
    diff = 0.1 if base is RATE else 0.9
    plan = incr.sample_size(base, diff=diff, alternative=alternative, **given)
    sought = "units" if "cycles" in given else "cycles"
    size = {"cycles": plan.cycles} | ({} if base.law.shared else {"units": plan.units})
    asked = {"diff": diff, "alternative": alternative}
    assert incr.power(base, **asked, **size).power == plan.power >= 0.8
    assert incr.power(base, **asked, **size | {sought: size[sought] - 1}).power < 0.8


@pytest.mark.parametrize(("base", "given"), SEARCHES)
def test_a_size_and_an_effect_answer_each_other(base, given):
    diff = 0.1 if base is RATE else 0.9
    plan = incr.sample_size(base, diff=diff, **given)
    size = {"cycles": plan.cycles} | ({} if base.law.shared else {"units": plan.units})
    effect = incr.mde(base, power=0.8, **size)
    assert effect.power == pytest.approx(0.8, rel=1e-12)
    assert 0.0 < effect.diff <= diff
    again = incr.sample_size(base, diff=effect.diff, **given)
    assert (again.units, again.cycles) == (plan.units, plan.cycles)


@pytest.mark.parametrize(
    ("base", "better", "way"),
    [(COIN, "lower", -1.0), (UNITS, "higher", 1.0), (SKEW, "lower", -1.0), (RATE, "lower", -1.0)],
)
def test_the_smallest_effect_is_on_the_good_side(base, better, way):
    spec = incr.Spec(metrics=[incr.mean("y", better=better)])
    size = {"units": 40, "cycles": 6 if base.cycles else 20}
    effect = incr.mde(base, spec, **size).diff
    assert effect * way > 0.0
    assert incr.power(base, diff=effect, **size).power == pytest.approx(0.8, rel=1e-12)
    assert incr.power(base, diff=effect * 0.99, **size).power < 0.8


def test_one_more_cycle_can_lose_the_power():
    # At 39 cycles both orders occur often enough, but a split too odd to pass takes the rest.
    base = Baseline.orders(Paired(probability=0.3, **SHARED), 4.0)
    asked = 1.0 - 1e-6
    assert incr.sample_size(base, diff=1e6, power=asked).cycles == 40
    assert incr.power(base, diff=1e6, cycles=39).power < asked
    assert incr.power(base, diff=1e6, cycles=41).power < incr.power(base, diff=1e6, cycles=40).power


def test_an_effect_is_found_though_a_larger_one_has_less_power():
    # The later period is 3 higher, which an uneven law turns into noise that moves with the effect.
    law = Paired(probability=0.3, **SHARED)
    schedule = draw(law, units=["a"], cycles=40, seed=3, control="control")
    noise = np.random.default_rng(1).integers(-4, 5, 80) / 4
    frame = schedule.to_frame("polars").with_columns(step=0, y=3.0 * pl.col("period") + noise)
    base = incr.Baseline.from_data(frame.drop("arm"), incr.mean("y"), design=schedule)
    spec = incr.Spec(metrics=[incr.mean("y", better="lower")])
    found = incr.mde(base, spec, cycles=5, power=0.825)
    assert found.power == pytest.approx(0.825)
    assert incr.power(base, diff=1000 * found.diff, cycles=5).power < 0.825


def test_a_shared_fixed_count_runs_long_enough_to_be_usable():
    base = Baseline.conversion(FixedCount(periods=5, treated={"t": 4}, **SHARED), 0.5, units=200)
    plan = incr.sample_size(base, diff=0.4)
    assert plan.power >= 0.8
    assert incr.power(base, diff=0.4, cycles=plan.cycles - 1).power < 0.8


def test_a_size_can_be_large():
    plan = incr.sample_size(UNITS, diff=0.05, cycles=6)
    normal = (stats.norm.isf(0.025) + stats.norm.ppf(0.8)) ** 2 * (4.0 / 0.05) ** 2
    assert plan.units == pytest.approx(normal, rel=1e-4)


def test_several_arms_share_the_level_and_the_hardest_sets_the_size():
    spec = incr.Spec(metrics=[incr.mean("y", role="primary", better="higher")], alpha=0.04)
    plan = incr.sample_size(TWO, spec, diff={"a": 1.0, "b": 1.0}, cycles=30)
    assert plan.alpha == 0.02
    assert (plan.arm, plan.units) == ("b", max(one.units for one in plan.arms.values()))
    assert plan.arms["a"].units < plan.units


def test_the_smallest_effect_of_a_guardrail_starts_at_its_margin():
    guard = incr.mean("y", role="guardrail", better="lower", margin_diff=1.0)
    plan = incr.mde(COIN, incr.Spec(metrics=[guard]), units=16, cycles=24)
    alone = incr.mde(COIN, units=16, cycles=24, alternative="greater")
    assert plan.diff == pytest.approx(1.0 - alone.diff, rel=1e-12)


def test_a_lift_is_the_difference_it_makes_of_controls_average():
    assert incr.sample_size(COIN, lift=-0.05, cycles=24) == incr.sample_size(
        COIN, diff=-1.0, cycles=24
    )
    levels = {"a": 10.0, "b": 40.0}
    arms = Baseline.windows(Coin(probability={"a": 0.3, "b": 0.3}, **OWN), 2.0, mean_control=levels)
    plan = incr.power(arms, lift=0.1, units=9, cycles=40)
    assert {arm: one.diff for arm, one in plan.arms.items()} == {"a": 1.0, "b": 4.0}


def test_a_plan_says_how_long_its_cycles_take():
    clock = {"first_step": datetime(2026, 1, 5, tzinfo=UTC), "step_length": timedelta(hours=1)}
    law = Paired(shared=False, washout=1, observe=2, burnout=1, **clock)  # 8 hours a cycle
    base = Baseline.conversion(law, 0.1)
    plan = incr.sample_size(base, lift=0.5, units=10)
    assert plan.lasts == plan.cycles * timedelta(hours=8)
    assert f"cycles={plan.cycles} (" in repr(plan)
    assert "cycles=117 (39 days)" in repr(incr.power(base, lift=0.5, units=10, cycles=117))
    assert "cycles=4 (32 hours)" in repr(incr.power(base, lift=0.5, units=10, cycles=4))
    # Nothing is known of steps that are only numbered, and no calendar holds 2**50 cycles.
    assert incr.power(RATE, lift=0.5, units=10, cycles=4).lasts is None
    assert incr.power(base, lift=0.5, units=2, cycles=2**50).lasts is None


def test_a_switchback_takes_no_traffic_and_its_cycles_say_how_long():
    with pytest.raises(incr.Unsupported) as refused:
        incr.sample_size(COIN, diff=0.9, cycles=24, traffic=incr.Traffic.weekly(35_000))
    assert (refused.value.field, refused.value.route) == ("traffic", "without traffic=")
    assert "step_length" in refused.value.reason
    assert incr.sample_size(COIN, diff=0.9, cycles=24).units


def test_a_list_of_sizes_gives_a_plan_for_each():
    plans = incr.power(COIN, diff=0.5, units=[8, 16], cycles=24)
    assert [plan.units for plan in plans] == [8, 16]
    assert plans[1] == incr.power(COIN, diff=0.5, units=16, cycles=24)


@pytest.mark.parametrize(("cycles", "codes"), [(20, ["few_windows"]), (400, [])])
def test_a_plan_with_few_windows_says_its_power_can_be_overstated(cycles, codes):
    plan = incr.power(TWO, diff=1.0, units=9, cycles=cycles)
    assert [note.code for note in plan.notes] == codes
    assert all(code in repr(plan) for code in codes)


@pytest.mark.parametrize(
    ("base", "numbers"),
    [
        (BLOCKS, ["4 (sd) between cycles", "one schedule"]),
        (TWO, ["'a'", "2 in control", "'b'", "3 in control"]),
        (RATE, ["control averages 0.2", "0.4 (sd) between units of 1 cycle"]),
    ],
)
def test_a_baseline_prints_the_numbers_a_planner_knows(base, numbers):
    assert all(number in repr(base) for number in numbers)


@pytest.mark.parametrize("law", [Paired(**OWN), Coin(probability=0.5, **OWN), BLOCK_LAW])
def test_a_plan_from_a_pilot_prints_what_it_rests_on(law):
    schedule, frame = _pilot(law, 12, 14)
    base = incr.Baseline.from_data(frame, incr.mean("y"), design=schedule)
    said = "pilot_cycles=14" if law.shared else "pilot_units=12"
    assert said in repr(incr.power(base, diff=1.0, units=12, cycles=20))
    assert "pilot_" not in repr(incr.power(COIN, diff=1.0, units=12, cycles=20))


def test_a_plan_from_history_prints_the_windows_it_used():
    rows = np.arange(26.0).reshape(2, 13) ** 2
    own, shared = (
        Baseline.from_history(Coin(probability=0.5, **law), rows, cycles=6) for law in (OWN, SHARED)
    )
    assert (own.pilot_units, own.pilot_cycles) == (2, None)
    assert (shared.pilot_units, shared.pilot_cycles) == (None, 12)


def test_a_plan_prints_the_units_it_assumed():
    schedule, frame = _pilot(Paired(probability=0.5, **SHARED), 3, 12)
    base = incr.Baseline.from_data(frame, incr.mean("y"), design=schedule)
    assert "units=3" in repr(incr.sample_size(base, diff=1.0))
    assert "units=" in repr(incr.power(BLOCKS, diff=1.0, cycles=50))


@pytest.mark.parametrize(
    ("ask", "reason"),
    [
        (lambda: incr.mde(ROSTER, cycles=4), "not_reached"),  # usable 6 times in 16
        (lambda: incr.mde(SKEW, units=2, cycles=6), "not_reached"),  # noise grows with the effect
        (lambda: incr.sample_size(UNITS, diff=0.0, cycles=6), "unfavourable_effect"),
        (
            lambda: incr.sample_size(COIN, diff=-1.0, alternative="greater", cycles=9),
            "unfavourable_effect",
        ),
        (lambda: incr.sample_size(UNITS, diff=1e-9, cycles=6), "search_limit"),
        (
            lambda: incr.sample_size(
                Baseline.windows(Coin(probability=0.1, **OWN), 1.0), diff=1.0, cycles=9
            ),
            "too_few_windows_expected",
        ),
        (lambda: incr.power(Baseline.orders(BLOCK_LAW, 0.0), diff=1.0, cycles=9), "flat_baseline"),
        (lambda: incr.power(RATE, diff=0.9, units=9, cycles=9), "no_effect_in_range"),
    ],
)
def test_a_missing_number_has_its_reason(ask, reason):
    plan = ask()
    assert plan.reason == reason
    assert None in (plan.units, plan.cycles, plan.diff, plan.power)


# The chance that a schedule cannot be analysed, against every schedule there is


def _orders(law):
    """The orders of a cycle with their chances: 0 for control, i for treatment i."""
    if isinstance(law, Paired):
        return {(0, 1): law.probability, (1, 0): 1 - law.probability}
    if isinstance(law, Coin):
        shares = list(getattr(law.probability, "values", lambda: [law.probability])())
        return {(code,): share for code, share in enumerate([1 - sum(shares), *shares])}
    labels = [code for code, n in enumerate(law.treated.values(), 1) for _ in range(n)]
    labels += [0] * (law.periods - len(labels))
    orders = set(itertools.permutations(labels))
    return dict.fromkeys(orders, 1 / len(orders))


def _lost(law, series, arms):
    """Whether these series of cycles leave some arm without support against control."""
    if isinstance(law, Coin):
        counts = [[one.count((code,)) for code in (0, *arms)] for one in series]
        return any(all(min(n[0], n[i]) < 2 for n in counts) for i in range(1, len(arms) + 1))
    cycles = [cycle for one in series for cycle in one]
    held = [set(position) for position in zip(*cycles, strict=True)]
    if isinstance(law, Paired):
        return law.shared and len(set(cycles)) < 2
    if len(arms) == len(law.treated):
        return any(len(arms) + 1 > len(position) for position in held)
    return any(len(position & {0, *arms}) == 1 for position in held)


@pytest.mark.parametrize(
    ("law", "units", "cycles", "arm"),
    [
        (Paired(probability=0.3, **SHARED), 1, 5, None),
        (FixedCount(periods=3, treated={"t": 1}, **SHARED), 1, 5, None),
        (FixedCount(periods=4, treated={"t": 1}, **OWN), 2, 2, None),
        (FixedCount(periods=3, treated={"a": 1, "b": 1}, **SHARED), 1, 4, None),
        (FixedCount(periods=4, treated={"a": 1, "b": 2}, **SHARED), 1, 3, None),
        (FixedCount(periods=4, treated={"a": 1, "b": 2}, **SHARED), 1, 3, "a"),
        (Coin(probability=0.3, **SHARED), 1, 6, None),
        (Coin(probability=0.3, **OWN), 2, 5, None),
        (Coin(probability={"a": 0.3, "b": 0.2}, **OWN), 2, 5, None),
        (Coin(probability={"a": 0.3, "b": 0.2}, **OWN), 2, 5, "b"),
    ],
)
def test_the_unusable_chance_counts_every_schedule(law, units, cycles, arm):
    orders = _orders(law)
    codes = {"a": 1, "b": 2, "t": 1}
    several = getattr(law, "treated", getattr(law, "probability", None))
    arms = [codes[arm]] if arm else range(1, len(several) + 1 if isinstance(several, dict) else 2)
    total = 0.0
    for drawn in itertools.product(orders, repeat=units * cycles):
        series = [drawn[i * cycles : (i + 1) * cycles] for i in range(units)]
        total += _lost(law, series, list(arms)) * math.prod(orders[one] for one in drawn)
    found = unusable_chance(law, units=units, cycles=cycles, arm=arm)
    counted = isinstance(law, FixedCount) and total >= 0.01
    assert found == pytest.approx(total, abs=0.006 if counted else 1e-10 * total)


def test_an_implausible_split_is_unusable():
    # Of 21 cycles, all of one order has a p-value of 2 / 2**21, below 1e-6; so has none other.
    assert unusable_chance(Paired(**OWN), units=21, cycles=1) == pytest.approx(2.0**-20)
    assert unusable_chance(Paired(**OWN), units=20, cycles=1) == 0.0


def test_a_rare_unusable_schedule_has_a_chance_all_the_same():
    # One of five positions is never control in 48 cycles; two at once hardly happen.
    law = FixedCount(periods=5, treated={"t": 4}, **SHARED)
    assert unusable_chance(law, cycles=48) == pytest.approx(5 * 0.8**48, rel=1e-3)
    plan = incr.power(Baseline.conversion(law, 0.5, units=200), diff=0.4, cycles=12)
    assert plan.power == pytest.approx(1.0 - unusable_chance(law, cycles=12))


# Baselines from a pilot and from history


def _pilot(law, units, cycles, seed=3, offset=50.0):
    names = [f"u{i}" for i in range(units)]
    schedule = draw(law, units=names, cycles=cycles, seed=seed, control="control")
    frame = schedule.to_frame("polars").with_columns(step=0)
    noise = np.random.default_rng(seed).integers(-8, 9, len(frame)) / 4
    y = offset + noise + (frame["arm"] != "control").to_numpy()
    return schedule, frame.drop("arm").with_columns(y=y, seen=y - offset > 0)


LAWS = [Paired(probability=0.7, **OWN), Paired(probability=0.3, **SHARED)]
LAWS += [FixedCount(periods=4, treated={"a": 1, "b": 2}, **law) for law in (OWN, SHARED)]


@pytest.mark.parametrize(("law", "further"), [*((law, 2.0) for law in LAWS), (LAWS[0], 0.0)])
def test_a_pilot_gives_the_error_it_would_have_at_any_effect(law, further):
    schedule, frame = _pilot(law, 12, 14)
    base = incr.Baseline.from_data(frame, incr.mean("y"), design=schedule)
    treated = (schedule.to_frame("polars")["arm"] != "control").to_numpy()
    moved = frame.with_columns(y=pl.col("y") + further * treated)
    pilot, later = (
        incr.analyze(data, design=schedule, metrics=[incr.mean("y")]).rows
        for data in (frame, moved)
    )
    for row, expected in zip(pilot, later, strict=True):
        plan = incr.power(base, diff=row.diff + further, units=12, cycles=14)
        plan = plan.arms.get(row.arm, plan)
        assert plan.se == pytest.approx(expected.se, rel=1e-9)
        assert plan.lift == pytest.approx(row.lift * (row.diff + further) / row.diff, rel=1e-9)


def test_a_lift_at_an_uneven_order_is_of_controls_level_in_all_windows():
    law = Paired(probability=0.7, **OWN)
    schedule, frame = _pilot(law, 12, 14)
    base = incr.Baseline.from_data(frame, incr.mean("y"), design=schedule)
    arms = schedule.to_frame("polars").sort("unit", "cycle", "period")["arm"].to_numpy()
    y = frame.sort("unit", "cycle", "period")["y"].to_numpy().reshape(12, 14, 2)
    first = arms.reshape(12, 14, 2)[..., 0] == "control"
    w = np.where(first, 1 / 1.4, 1 / 0.6)
    treated = np.where(first, y[..., 1], y[..., 0])
    control = np.where(first, y[..., 0], y[..., 1])
    effect = (w * (treated - control)).mean()
    level = y.mean() - effect / 2
    plan = incr.power(base, lift=0.1, units=12, cycles=14)
    assert plan.diff == pytest.approx(0.1 * level, rel=1e-12)


@pytest.mark.parametrize("law", LAWS)
def test_a_pilots_conversions_get_the_noise_of_the_rate_an_effect_leads_to(law):
    schedule, frame = _pilot(law, 40, 40)
    seen = np.random.default_rng(5).random(len(frame)) < 0.05
    base = incr.Baseline.from_data(
        frame.with_columns(seen=seen), incr.conversion("seen"), design=schedule
    )
    known = Baseline.conversion(law, 0.05, **({"units": 40} if law.shared else {}))
    plan, expected = (incr.power(one, diff=0.2, units=40, cycles=40) for one in (base, known))
    assert plan.se == pytest.approx(expected.se, rel=0.06)


def test_more_cycles_narrow_a_units_own_noise_and_not_how_units_differ():
    # Every unit's cycles differ from its mean by 1 either way, and the units' effects by 2.
    law = FixedCount(periods=3, treated={"t": 1}, **OWN)
    schedule = draw(law, units=[f"u{i}" for i in range(12)], cycles=4, seed=1, control="control")
    treated = pl.col("arm") == "t"
    unit = pl.col("unit").str.slice(1).cast(pl.Int64)
    effect = 5.0 + 2.0 * (unit % 2 * 2 - 1) + (pl.col("cycle") % 2 * 2 - 1)
    frame = schedule.to_frame("polars").with_columns(step=0, y=treated * effect).drop("arm")
    base = incr.Baseline.from_data(frame, incr.mean("y"), design=schedule)
    between, within = 4.0 * 12 / 11, 1.0 * 4 / 3
    for cycles in (1, 4, 100):
        plan = incr.power(base, diff=5.0, units=9, cycles=cycles)
        expected = between - within / 4 + within / cycles
        assert plan.se == pytest.approx(math.sqrt(expected / 9), rel=1e-12)
    # The units' own part keeps so few from ever finding a small effect.
    assert incr.sample_size(base, diff=1.0, units=9).reason == "search_limit"


@pytest.mark.parametrize(("units", "codes"), [(5, ["small_pilot"]), (10, [])])
def test_a_plan_from_a_small_pilot_says_how_far_off_it_can_be(units, codes):
    schedule, frame = _pilot(Paired(**OWN), units, 6)
    base = incr.Baseline.from_data(frame, incr.mean("y"), design=schedule)
    plan = incr.sample_size(base, diff=1.0, cycles=6)
    notes = [note for note in plan.notes if note.code == "small_pilot"]
    assert [note.code for note in notes] == codes
    if codes:  # one pilot in five measures a variance below this share of the true one
        assert notes[0].details["factor"] == pytest.approx(4 / stats.chi2.ppf(0.2, 4))


def test_a_pilot_of_a_coin_raises_the_spread_within_units():
    schedule, frame = _pilot(Coin(probability=0.4, **SHARED), 1, 40)
    base = incr.Baseline.from_data(frame, incr.mean("y"), design=schedule)
    y, arm = frame["y"].to_numpy(), schedule.to_frame("polars")["arm"].to_numpy()
    control = y[arm == "control"]
    df = len(control) - 1
    raised = math.sqrt(control.var(ddof=1) * df / stats.chi2.ppf(0.2, df))
    (spread,) = base.spreads.values()
    assert spread.sd == pytest.approx(raised, rel=1e-12)
    assert spread.level == pytest.approx(control.mean())


@pytest.mark.parametrize("law", [Paired(probability=0.7, **OWN), Coin(probability=0.4, **OWN)])
def test_neither_row_order_nor_an_offset_moves_a_plan(law):
    schedule, frame = _pilot(law, 6, 12)
    far = frame.with_columns(y=pl.col("y") + 2.0**40)
    asked = [
        incr.sample_size(
            incr.Baseline.from_data(data, incr.mean("y"), design=schedule), diff=0.5, cycles=12
        )
        for data in (frame, frame.sample(fraction=1.0, shuffle=True, seed=1).to_pandas(), far)
    ]
    assert asked[0].units == asked[1].units == asked[2].units
    assert asked[2].power == pytest.approx(asked[0].power, rel=1e-9)


def test_history_is_cut_into_stretches_as_long_as_the_plan():
    level = np.repeat([0.0, 100.0], 6)  # a slow change that no stretch of six windows sees
    rows = [level + [1, 2, 3, 4, 5, 6] * 2, 50 + level + [6, 5, 4, 3, 2, 1] * 2]
    base = Baseline.from_history(Coin(probability=0.5, **OWN), rows, cycles=6)
    raised = math.sqrt(3.5 * 20 / stats.chi2.ppf(0.2, 20))
    assert base.spreads["treatment"].sd == pytest.approx(raised, rel=1e-12)
    # Units that share a schedule count by their mean, and these two cancel but for the level.
    shared = Baseline.from_history(Coin(probability=0.5, **SHARED), rows, cycles=6)
    assert shared.spreads["treatment"].sd == pytest.approx(0.0, abs=1e-12)
    # A ratio that is the same in every window has no spread, whatever its parts do.
    below = [np.arange(1.0, 13.0), np.arange(2.0, 14.0)]
    ratio = Baseline.from_history(
        Coin(probability=0.5, **OWN), [2 * one for one in below], denominators=below
    )
    assert ratio.spreads["treatment"].sd == pytest.approx(0.0, abs=1e-12)


# Refusals


COIN_LAW = Coin(probability=0.5, **OWN)
RATE_LAW = FixedCount(periods=4, treated={"t": 2}, **OWN)


def _baseline(law, metric, cycles=14, **columns):
    """That of a small pilot with some columns changed."""
    schedule, frame = _pilot(law, 12, cycles)
    return incr.Baseline.from_data(frame.with_columns(**columns), metric, design=schedule)


Y = incr.mean("y")


SPEC = incr.Spec(metrics=[incr.mean("y", role="secondary")])
LIFT = incr.Spec(metrics=[incr.mean("y", role="guardrail", better="higher", margin_lift=0.1)])


@pytest.mark.parametrize(
    ("ask", "code", "field"),
    [
        (lambda: incr.sample_size(UNITS, lift=0.1, cycles=6), "unsupported", "lift"),
        (
            lambda: incr.power(
                UNITS,
                incr.Spec(metrics=[incr.mean("y")], alpha=1e-4),
                diff=1.0,
                units=9,
                cycles=6,
            ),
            "out_of_range",
            "alpha",
        ),
        (lambda: incr.sample_size(COIN, diff=1.0), "missing_option", "cycles"),
        (
            lambda: incr.sample_size(COIN, diff=1.0, units=9, cycles=9),
            "conflicting_option",
            "cycles",
        ),
        (lambda: incr.sample_size(ROSTER, diff=1.0, cycles=9), "conflicting_option", "cycles"),
        (lambda: incr.sample_size(UNITS, diff=1.0, units=9), "unsupported", "units"),
        (lambda: incr.power(UNITS, diff=1.0, units=9, cycles=7), "unsupported", "cycles"),
        (lambda: incr.power(COIN, diff=1.0, cycles=24), "missing_option", "units"),
        (lambda: incr.power(COIN, diff=1.0, units=50, cycles=3), "out_of_range", "cycles"),
        (lambda: incr.power(TWO, diff={"a": 1.0}, units=9, cycles=9), "invalid_option", "diff"),
        (lambda: incr.mde(COIN, SPEC, units=9, cycles=9), "unsupported", "role"),
        (lambda: incr.mde(COIN, LIFT, units=9, cycles=9), "unsupported", "margin_lift"),
        (lambda: Baseline.orders(Coin(probability=0.5, **OWN), 1.0), "unsupported", "law"),
        (lambda: Baseline.orders(Paired(**OWN), 1.0), "missing_option", "cycles"),
        (lambda: Baseline.conversion(RATE_LAW, 0.2, units=9), "conflicting_option", "units"),
        (
            lambda: Baseline.conversion(FixedCount(periods=3, treated={"t": 1}, **SHARED), 0.2),
            "missing_option",
            "units",
        ),
        (lambda: Baseline.conversion(COIN_LAW, 0.2), "unsupported", "law"),
        (lambda: unusable_chance(RATE_LAW, units=2**40, cycles=2**40), "out_of_range", "units"),
        (
            lambda: incr.power(_baseline(RATE_LAW, Y, cycles=1), diff=1.0, units=9, cycles=2),
            "unsupported",
            "cycles",
        ),
        (
            lambda: Baseline.from_history(Coin(probability=0.5, **OWN), [[1.0] * 9], cycles=10),
            "out_of_range",
            "cycles",
        ),
        (lambda: unusable_chance(Paired(**OWN), cycles=9), "missing_option", "units"),
        (lambda: incr.power(COIN, diff=1.0, units=[], cycles=9), "missing_option", "units"),
        (lambda: Baseline.orders(BLOCK_LAW, 4.0, cycles=6), "conflicting_option", "cycles"),
        (
            lambda: Baseline.from_history(COIN_LAW, [[1.0] * 9], denominators=[[1.0] * 8]),
            "invalid_option",
            "denominators",
        ),
        (
            lambda: _baseline(RATE_LAW, incr.ratio("y", "w"), w=pl.col("y") - 9),
            "unsupported",
            "metric",
        ),
        (
            lambda: _baseline(RATE_LAW, Y, y=pl.when(pl.int_range(pl.len()) > 0).then("y")),
            "missing_values",
            "metric",
        ),
        (lambda: _baseline(COIN_LAW, Y, y=1e200 * pl.col("y")), "not_representable", "metric"),
    ],
)
def test_a_refusal_names_the_field_and_a_route(ask, code, field):
    with pytest.raises(incr.IncrementError) as refused:
        ask()
    assert (refused.value.code, refused.value.field) == (code, field)
    assert refused.value.route


@pytest.mark.parametrize("pilot", [incr.mean("y", missing="zero"), incr.mean("z")])
def test_a_baseline_of_another_measure_is_refused(pilot):
    schedule, frame = _pilot(Paired(probability=0.5, **OWN), 12, 6)
    base = incr.Baseline.from_data(frame.with_columns(z=2.0 * pl.col("y")), pilot, design=schedule)
    with pytest.raises(incr.IncrementError) as refused:
        incr.sample_size(base, incr.Spec(metrics=[incr.mean("y")]), diff=1.0, cycles=6)
    assert (refused.value.code, refused.value.field) == ("conflicting_option", "baseline")
    assert "design=<the same design>" in refused.value.route


def test_a_baseline_of_the_same_measure_under_another_name_sizes():
    schedule, frame = _pilot(Paired(probability=0.5, **OWN), 12, 6)
    named = incr.mean("y", name="orders")
    base = incr.Baseline.from_data(frame, named, design=schedule)
    plan = incr.sample_size(base, incr.Spec(metrics=[incr.mean("y")]), diff=1.0, cycles=6)
    assert plan.units is not None


def test_a_size_too_small_to_plan_offers_the_effect_found_at_that_size():
    with pytest.raises(incr.Unsupported) as refused:
        incr.sample_size(UNITS, diff=2.0, units=8)
    assert "incr.mde(<the baseline>, units=8, cycles=6)" in refused.value.route
    assert incr.mde(UNITS, units=8, cycles=6).diff > 0.0


def test_a_plan_whose_schedules_are_nearly_all_refused_says_so_and_is_no_size_to_run():
    law = FixedCount(periods=20, treated={"t": 1}, **OWN)
    base, stores = Baseline.conversion(law, 0.1), [f"s{i}" for i in range(8)]
    run = {"units": stores, "seed": 1, "control": "c"}
    plan = incr.power(base, diff=0.4, units=8, cycles=1)
    (note,) = [n for n in plan.notes if n.code == "unsupported_schedule"]
    assert note.details["unusable"] >= 0.95
    with pytest.raises(incr.InvalidData) as refused:
        draw(law, cycles=1, **run)
    assert refused.value.code == note.code
    sized = incr.sample_size(base, diff=0.4, units=8)
    assert note.code not in [n.code for n in sized.notes]
    assert draw(law, cycles=sized.cycles, **run)
