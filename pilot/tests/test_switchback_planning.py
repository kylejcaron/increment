"""Sizing a switchback by formula, and the chance that a schedule cannot be analysed."""

import itertools
import math

import incr
import numpy as np
import polars as pl
import pytest
from incr.switchback import Baseline, Coin, FixedCount, Paired, Simulation, draw, unusable_chance
from scipy import stats

ONE = {"washout": 0, "observe": 1}
SHARED, OWN = {"shared": True, **ONE}, {"shared": False, **ONE}
COIN = Baseline.windows(Coin(probability=0.5, **OWN), 2.0, mean_control=20.0)
ROSTER = Baseline.windows(Coin(probability=0.5, **SHARED), 2.0)
TWO = Baseline.windows(Coin(probability={"a": 0.3, "b": 0.2}, **OWN), {"a": 2.0, "b": 3.0})
UNITS = Baseline.orders(Paired(probability=0.5, **OWN), 4.0, cycles=6)
BLOCKS = Baseline.orders(Paired(probability=0.8, **SHARED), 4.0)
BLOCK_LAW = Paired(probability=0.5, **SHARED)
SKEW = Baseline.orders(
    Paired(probability=0.3, **OWN), 4.0, cycles=6, at=1.0, sd_weight=0.6, correlation=-0.7
)
STEEP = Baseline.orders(
    Paired(probability=0.3, **OWN), 4.0, cycles=6, at=1.0, sd_weight=1.4, correlation=-0.3
)
RATE = Baseline.conversion(FixedCount(periods=4, treated={"t": 2}, **OWN), 0.2, units=20, cycles=5)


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


def test_the_spread_moves_with_the_effect():
    by = 0.6 * (3.0 - 1.0)  # from the effect the spread was measured at
    variance = 4.0**2 + 2 * -0.7 * 4.0 * by + by**2
    plan = incr.power(SKEW, diff=3.0, units=9, cycles=6)
    assert plan.se == pytest.approx(math.sqrt(variance / 9), rel=1e-12)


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
    # Of two blocks one must run each order, which half of all draws do.
    plan = incr.power(Baseline.orders(BLOCK_LAW, 4.0), diff=1e6, cycles=2)
    assert (plan.unusable, plan.power) == (0.5, pytest.approx(0.5))
    assert incr.power(ROSTER, diff=1e6, cycles=4).power == pytest.approx(6 / 16)
    # Units with schedules of their own have the chance beside a power that leaves it out.
    apart = incr.power(SKEW, diff=1.0, units=500, cycles=6)
    known = stats.nct.sf(stats.t.isf(0.025, 499), 499, 1.0 / (4.0 / math.sqrt(500)))
    assert apart.unusable > 1e-7
    assert apart.power == pytest.approx(known, rel=1e-9)


# The searches

SEARCHES = [(COIN, {"cycles": 24}), (COIN, {"units": 9}), (ROSTER, {}), (UNITS, {"cycles": 6})]
SEARCHES += [(BLOCKS, {}), (TWO, {"cycles": 30}), (SKEW, {"cycles": 6})]


@pytest.mark.parametrize(("base", "given"), SEARCHES)
@pytest.mark.parametrize("alternative", ["two-sided", "greater"])
def test_a_size_is_the_smallest_with_the_power(base, given, alternative):
    plan = incr.sample_size(base, diff=0.9, alternative=alternative, **given)
    sought = "units" if "cycles" in given else "cycles"
    size = {"cycles": plan.cycles} | ({} if base.law.shared else {"units": plan.units})
    asked = {"diff": 0.9, "alternative": alternative}
    assert incr.power(base, **asked, **size).power == plan.power >= 0.8
    assert incr.power(base, **asked, **size | {sought: size[sought] - 1}).power < 0.8


@pytest.mark.parametrize(("base", "given"), SEARCHES)
def test_a_size_and_an_effect_answer_each_other(base, given):
    plan = incr.sample_size(base, diff=0.9, **given)
    size = {"cycles": plan.cycles} | ({} if base.law.shared else {"units": plan.units})
    effect = incr.mde(base, power=0.8, **size)
    assert effect.power == pytest.approx(0.8, rel=1e-12)
    assert 0.0 < effect.diff <= 0.9
    again = incr.sample_size(base, diff=effect.diff, **given)
    assert (again.units, again.cycles) == (plan.units, plan.cycles)


@pytest.mark.parametrize("base", [COIN, UNITS, SKEW])
@pytest.mark.parametrize(("better", "way"), [("higher", 1.0), ("lower", -1.0)])
def test_the_smallest_effect_is_on_the_good_side(base, better, way):
    spec = incr.Spec(metrics=[incr.mean("y", better=better)])
    size = {"units": 40, "cycles": 6 if base.cycles else 20}
    effect = incr.mde(base, spec, **size).diff
    assert effect * way > 0.0
    assert incr.power(base, diff=effect, **size).power == pytest.approx(0.8, rel=1e-12)
    assert incr.power(base, diff=effect * 0.99, **size).power < 0.8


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


def test_a_list_of_sizes_gives_a_plan_for_each():
    plans = incr.power(COIN, diff=0.5, units=[8, 16], cycles=24)
    assert [plan.units for plan in plans] == [8, 16]
    assert plans[1] == incr.power(COIN, diff=0.5, units=16, cycles=24)


@pytest.mark.parametrize(("cycles", "codes"), [(20, ["few_windows"]), (400, [])])
def test_a_plan_with_few_windows_says_its_power_can_be_overstated(cycles, codes):
    plan = incr.power(TWO, diff=1.0, units=9, cycles=cycles)
    assert [note.code for note in plan.notes] == codes
    assert all(code in repr(plan) for code in codes)


def test_a_plan_prints_the_units_it_assumed():
    schedule, frame = _pilot(Paired(probability=0.5, **SHARED), 3, 12)
    base = incr.Baseline.from_data(frame, incr.mean("y"), design=schedule)
    assert "units=3" in repr(incr.sample_size(base, diff=1.0))
    assert "units=" in repr(incr.power(BLOCKS, diff=1.0, cycles=50))


@pytest.mark.parametrize(
    ("ask", "reason"),
    [
        (lambda: incr.mde(ROSTER, cycles=4), "not_reached"),  # usable 6 times in 16
        (lambda: incr.mde(STEEP, units=8, cycles=6), "not_reached"),  # noise outgrows the effect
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
            "too_few_windows",
        ),
        (lambda: incr.power(Baseline.orders(BLOCK_LAW, 0.0), diff=1.0, cycles=9), "zero_variance"),
        (
            lambda: incr.power(
                Baseline.orders(BLOCK_LAW, 1.0, effects=(-1.0, 1.0)), diff=2.0, cycles=9
            ),
            "no_effect_in_range",
        ),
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
    assert found == pytest.approx(total, rel=1e-10)


def test_an_implausible_split_is_unusable():
    # Of 21 cycles, all of one order has a p-value of 2 / 2**21, below 1e-6; so has none other.
    assert unusable_chance(Paired(**OWN), units=21, cycles=1) == pytest.approx(2.0**-20)
    assert unusable_chance(Paired(**OWN), units=20, cycles=1) == 0.0


def test_a_design_with_too_many_terms_is_bounded():
    law = FixedCount(periods=12, treated={"a": 3, "b": 3, "c": 3}, **SHARED)
    with pytest.raises(incr.OutOfRange) as refused:
        unusable_chance(law, cycles=20)
    bounds = refused.value.details
    pair = unusable_chance(law, cycles=20, arm="a")
    assert 0.0 < pair <= bounds["at_least"] <= bounds["at_most"] <= 1.0


# Baselines from a pilot and from history


def _pilot(law, units, cycles, seed=3, offset=50.0):
    names = [f"u{i}" for i in range(units)]
    schedule = draw(law, units=names, cycles=cycles, seed=seed, control="control")
    frame = schedule.to_frame("polars").with_columns(step=0)
    noise = np.random.default_rng(seed).integers(-8, 9, len(frame)) / 4
    y = offset + noise + (frame["arm"] != "control").to_numpy()
    return schedule, frame.drop("arm").with_columns(y=y, seen=y - offset > 0)


def test_a_pilot_of_paired_orders_gives_its_own_spread():
    schedule, frame = _pilot(Paired(probability=0.5, **OWN), 12, 6)
    base = incr.Baseline.from_data(frame, incr.mean("y"), design=schedule)
    row = incr.analyze(frame, design=schedule, metrics=[incr.mean("y")]).rows[0]
    plan = incr.power(base, diff=row.diff, units=12, cycles=6)
    assert plan.se == pytest.approx(row.se, rel=1e-12)
    assert plan.lift == pytest.approx(row.lift, rel=1e-12)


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
    # A ratio that is the same in every window has no spread, whatever its parts do.
    below = [np.arange(1.0, 13.0), np.arange(2.0, 14.0)]
    ratio = Baseline.from_history(
        Coin(probability=0.5, **OWN), [2 * one for one in below], denominators=below
    )
    assert ratio.spreads["treatment"].sd == pytest.approx(0.0, abs=1e-12)


# Refusals


def _fixed_pilot():
    schedule, frame = _pilot(FixedCount(periods=4, treated={"t": 2}, **OWN), 6, 8)
    return incr.Baseline.from_data(frame, incr.mean("y"), design=schedule)


SPEC = incr.Spec(metrics=[incr.mean("y", role="secondary")])
LIFT = incr.Spec(metrics=[incr.mean("y", role="guardrail", better="higher", margin_lift=0.1)])


@pytest.mark.parametrize(
    ("ask", "code", "field"),
    [
        (lambda: incr.sample_size(COIN, lift=0.1, cycles=24), "unsupported", "lift"),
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
        (lambda: incr.mde(RATE, units=20, cycles=5), "missing_option", "simulate"),
        (
            lambda: incr.sample_size(_fixed_pilot(), diff=1.0, cycles=8),
            "missing_option",
            "simulate",
        ),
        (
            lambda: incr.mde(COIN, units=9, cycles=9, simulate=Simulation()),
            "unsupported",
            "simulate",
        ),
        (lambda: incr.mde(COIN, SPEC, units=9, cycles=9), "unsupported", "role"),
        (lambda: incr.mde(COIN, LIFT, units=9, cycles=9), "unsupported", "margin_lift"),
        (lambda: Baseline.orders(Coin(probability=0.5, **OWN), 1.0), "unsupported", "law"),
        (lambda: Baseline.orders(Paired(**OWN), 1.0), "missing_option", "cycles"),
        (
            lambda: Baseline.from_history(Coin(probability=0.5, **OWN), [[1.0] * 9], cycles=10),
            "out_of_range",
            "cycles",
        ),
        (lambda: unusable_chance(Paired(**OWN), cycles=9), "missing_option", "units"),
    ],
)
def test_a_refusal_names_the_field_and_a_route(ask, code, field):
    with pytest.raises(incr.IncrError) as refused:
        ask()
    assert (refused.value.code, refused.value.field) == (code, field)
    assert refused.value.route
