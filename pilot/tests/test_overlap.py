"""Experiments on the same units: the comparisons, what thin groups leave, scans and planning."""

import math
import pickle
from itertools import product

import ibis
import incr
import numpy as np
import polars as pl
import pytest
from incr import overlap
from scipy import optimize, stats

pytestmark = pytest.mark.filterwarnings("ignore:fetch_arrow_table:DeprecationWarning")  # from Ibis
ARMS = {"arms": ["checkout", "banner"], "controls": ["old", False]}
SHARES = [{"old": 0.4, "new": 0.6}, {False: 3, True: 1}]
LABELS = (("old", "new"), (False, True))
GROUPS = [(0, 0), (1, 0), (0, 1), (1, 1)]  # checkout, banner
RNG = np.random.default_rng(3)
VALUES = {
    group: RNG.gamma(4.0, mean / 4.0, size)
    for group, mean, size in zip(GROUPS, (10.0, 11.0, 12.5, 12.0), (90, 120, 40, 65), strict=True)
}


def units(values, **columns):
    """A row per unit; `values` maps the bits of both arms to the metric's values."""
    rows = [(LABELS[0][a], LABELS[1][b], float(y)) for (a, b), many in values.items() for y in many]
    table = pl.DataFrame(rows, schema=["checkout", "banner", "orders"], orient="row")
    return table.with_columns(id=pl.format("u{}", pl.int_range(pl.len())), **columns)


TABLE = units(VALUES)
ORDERS = incr.mean("orders")


def analyze(data=TABLE, metrics=(ORDERS,), **given):
    return overlap.analyze(data, metrics=list(metrics), **(ARMS | given))


def spread(size, mean=10.0, scale=1.0):
    """Values around a mean, the same on every run."""
    return mean + scale * ((7 * np.arange(size)) % 13 - 6.0)


def ones(size, successes):
    return (np.arange(size) < successes).astype(float)


def everything(shares=SHARES):
    names = [f"checkout with banner {word}" for word in ("off", "on")]
    names += [f"banner with checkout {word}" for word in ("off", "on")]
    names += (
        ["checkout with banner as planned", "banner with checkout as planned"] if shares else []
    )
    return [*names, "both", "interaction"]


# The comparisons


def test_each_comparison_is_a_weighted_sum_of_group_averages():
    """Against the formulas written out, at a level of 5% shared by eight tests."""
    result = analyze(allocations=SHARES, compare=everything())
    a, b = (0.4, 0.6), (0.75, 0.25)
    weights = {
        "checkout with banner off": (-1, 1, 0, 0),
        "checkout with banner on": (0, 0, -1, 1),
        "checkout with banner as planned": (-b[0], b[0], -b[1], b[1]),
        "banner with checkout off": (-1, 0, 1, 0),
        "banner with checkout on": (0, -1, 0, 1),
        "banner with checkout as planned": (-a[0], -a[1], a[0], a[1]),
        "both": (-1, 0, 0, 1),
        "interaction": (1, -1, -1, 1),
    }
    assert [row.comparison for row in result.rows] == list(weights)
    mean = np.array([VALUES[g].mean() for g in GROUPS])
    size = np.array([len(VALUES[g]) for g in GROUPS])
    noise = np.array([VALUES[g].var(ddof=1) for g in GROUPS]) / size
    for row in result.rows:
        w = np.array(weights[row.comparison], dtype=float)
        parts = w**2 * noise
        df = parts.sum() ** 2 / (parts**2 / (size - 1)).sum()
        effect, se = w @ mean, math.sqrt(parts.sum())
        half = stats.t.isf(0.05 / 16, df) * se
        p = 2 * stats.t.sf(abs(effect) / se, df)
        want = (effect, se, df, effect - half, effect + half, p, min(1, 8 * p), 1 - 0.05 / 8)
        have = (row.effect, row.se, row.df, row.effect_lower, row.effect_upper)
        have = (*have, row.p_value, row.p_adjusted, row.confidence)
        assert have == pytest.approx(want, rel=1e-9)
        assert row.effect == pytest.approx(row.on - row.off, rel=1e-9)
        assert (row.n, row.n_smallest) == (size[w != 0].sum(), size[w != 0].min())
    alone = result.row(comparison="checkout with banner on")
    assert (alone.off, alone.on) == pytest.approx((mean[2], mean[3]))
    both = result.row(comparison="interaction")
    assert (both.off, both.on) == pytest.approx((mean[1] - mean[0], mean[3] - mean[2]))


def test_a_lift_is_every_ratio_the_data_do_not_rule_out():
    result = analyze(compare=everything(None))
    size = {g: len(VALUES[g]) for g in GROUPS}
    for b, word in enumerate(("off", "on")):
        off, on = VALUES[0, b], VALUES[1, b]
        row = result.row(comparison=f"checkout with banner {word}")
        t = stats.t.isf(0.05 / 12, min(size[0, b], size[1, b]) - 1)

        def outside(lift, off=off, on=on, t=t):
            gap = on.mean() - (1 + lift) * off.mean()
            noise = on.var(ddof=1) / len(on) + (1 + lift) ** 2 * off.var(ddof=1) / len(off)
            return abs(gap) - t * math.sqrt(noise)

        assert row.lift == pytest.approx(on.mean() / off.mean() - 1)
        ends = optimize.brentq(outside, -0.99, row.lift), optimize.brentq(outside, row.lift, 9)
        assert (row.lift_lower, row.lift_upper) == pytest.approx(ends, rel=1e-9)
    one, other = result.rows[:2]
    row = result.row(comparison="interaction")
    assert row.lift == pytest.approx(other.lift - one.lift)
    ends = other.lift_lower - one.lift_upper, other.lift_upper - one.lift_lower
    assert (row.lift_lower, row.lift_upper) == pytest.approx(ends)
    alone = analyze().row(comparison="interaction")  # its effects are not tested, so no ends
    assert alone.lift == pytest.approx(row.lift) and alone.lift_lower is None


@pytest.mark.parametrize(
    ("low", "why"), [(0.0, "nonpositive_mean"), (0.05, "unreliable_lift"), (5.0, None)]
)
def test_no_lift_over_an_average_near_zero(low, why):
    values = {g: spread(40, 5.0) for g in GROUPS} | {(0, 0): spread(39, low)}
    result = analyze(units(values), compare=everything(None))
    row, whole = result.row(comparison="checkout with banner off"), result.rows[-1]
    assert (row.lift_reason, whole.lift_reason) == (why, why)
    assert (row.lift is None) == (whole.lift is None) == (why is not None)
    assert row.effect_lower is not None


def test_three_experiments_ask_about_the_first():
    mean = {
        bits: 10.0 + 2 * bits[0] - 3 * bits[0] * bits[1] + 4 * math.prod(bits)
        for bits in product((0, 1), repeat=3)
    }
    rows = [
        (*("xy"[bit] for bit in bits), y)
        for bits, at in mean.items()
        for y in spread(30, at).tolist()
    ]
    table = pl.DataFrame(rows, schema=["a", "b", "c", "y"], orient="row")
    result = overlap.analyze(
        table, arms=["a", "b", "c"], controls=["x"] * 3, metrics=[incr.mean("y")]
    )
    want = {
        "a with b off, c off": 2.0,
        "a with b off, c on": 2.0,
        "a with b on, c off": -1.0,
        "a with b on, c on": 3.0,
        "interaction with c off": -3.0,
        "interaction with c on": 1.0,
        "interaction": 4.0,
    }
    assert {row.comparison: row.effect for row in result.rows} == pytest.approx(want)
    assert {row.confidence for row in result.rows} == {1 - 0.05 / 7}
    last = result.rows[-1]
    assert (last.off, last.on, last.n) == (pytest.approx(-3.0), pytest.approx(1.0), 240)


# What is concluded


def test_only_what_is_compared_shares_the_level():
    rows = analyze().rows
    assert [row.finding for row in rows[:-1]] == ["not_tested"] * 5
    assert all(
        row.reason == "not_tested" and row.effect_lower is None and row.se for row in rows[:-1]
    )
    assert rows[-1].confidence == 0.95
    metrics = [
        incr.mean("orders", name="x", role="primary", better="higher"),
        incr.mean("orders", name="y"),
    ]
    metrics += [incr.mean("orders", name="z", role="guardrail", better="higher", margin_diff=1.0)]
    tested = [
        (row.metric, row.comparison) for row in analyze(metrics=metrics).rows if row.confidence
    ]
    assert tested == [("x", "both"), ("x", "interaction"), ("y", "interaction"), ("z", "both")]
    chosen = analyze(metrics=metrics, compare={"y": ["both"]})
    assert [(r.metric, r.comparison, r.confidence) for r in chosen.rows if r.confidence] == [
        ("y", "both", 0.95)
    ]


@pytest.mark.parametrize(
    ("shift", "option", "finding"),
    [
        (4.0, {}, "higher"),
        (-4.0, {}, "lower"),
        (0.1, {}, "inconclusive"),
        (4.0, {"better": "higher"}, "better"),
        (4.0, {"better": "lower"}, "worse"),
        (-0.1, {"better": "higher", "margin_diff": 4.0}, "no_worse"),
        (0.1, {"better": "lower", "margin_diff": 4.0}, "no_worse"),
        (-8.0, {"better": "higher", "margin_diff": 4.0}, "worse"),
        (8.0, {"better": "lower", "margin_diff": 4.0}, "worse"),
        (-4.0, {"better": "higher", "margin_diff": 4.0}, "inconclusive"),
    ],
)
def test_findings(shift, option, finding):
    values = {g: spread(60, 10.0) for g in GROUPS} | {(1, 1): spread(60, 10.0 + shift)}
    row = analyze(units(values), [incr.mean("orders", **option)], compare=["both"]).row(
        comparison="both"
    )
    assert row.finding == finding
    null = {"higher": -4.0, "lower": 4.0}[option["better"]] if "margin_diff" in option else 0.0
    assert row.p_value == pytest.approx(2 * stats.t.sf(abs(row.effect - null) / row.se, row.df))
    if "margin_diff" not in option and finding != "inconclusive":  # an interaction has no good side
        whole = analyze(units(values), [incr.mean("orders", **option)]).rows[-1]
        assert whole.finding == ("higher" if shift > 0 else "lower")


@pytest.mark.parametrize(
    ("last", "kind", "reason", "shows"),
    [
        (spread(30), "mean", None, "interval"),
        (spread(29), "mean", "small_group", "interval"),
        (np.full(50, 0.1), "mean", "zero_variance", "effect"),
        (spread(1), "mean", "too_few_units", "effect"),
        ([math.nan] * 3, "mean", "no_values", "nothing"),
        ([], "mean", "no_units", "nothing"),
        (ones(60, 10), "conversion", None, "interval"),
        (ones(60, 9), "conversion", "few_conversions", "interval"),
        (ones(60, 50), "conversion", None, "interval"),
        (ones(60, 51), "conversion", "few_conversions", "interval"),
    ],
)
def test_a_thin_group_costs_only_the_comparisons_that_need_it(last, kind, reason, shows):
    first = ones(80, 40) if kind == "conversion" else spread(80)
    table = units(dict.fromkeys(GROUPS[:3], first) | {(1, 1): last})
    metric = getattr(incr, kind)("orders", missing="skip")
    result = analyze(table, [metric], compare=everything(None))
    for row in result.rows:
        needs = row.comparison not in ("checkout with banner off", "banner with checkout off")
        assert row.reason == (reason if needs else None)
        if needs and reason:
            assert row.finding == ("inconclusive" if shows == "interval" else "unavailable")
            have = row.effect is not None, row.effect_lower is not None
            assert have == (shows != "nothing", shows == "interval")


def test_launching_both():
    values = {g: spread(60, 10.0) for g in GROUPS} | {(1, 1): spread(60, 14.0)}
    table = units(values, cost=pl.col("orders") * 0.1, late=pl.lit("new"))
    even = [{"old": 1, "new": 1}, {False: 1, True: 1}]
    gain = incr.mean("orders", role="primary", better="higher")
    guard = incr.mean("cost", role="guardrail", better="lower", margin_diff=2.0)
    tight = incr.mean("cost", role="guardrail", better="lower", margin_diff=0.1)

    def decided(metrics, table=table, allocations=even, **given):
        found = analyze(table, metrics, allocations=allocations, **given).decision
        return found.verdict, found.reasons

    assert decided([gain, guard]) == ("pass", ())
    assert decided([gain, tight]) == ("block", ("guardrail_inconclusive",))
    flipped = incr.mean("orders", role="primary", better="lower")
    assert decided([flipped]) == ("block", ("primary_worse",))
    none = "not_evaluated", ("primary_unavailable",)
    assert decided([gain], compare=["interaction"]) == decided([ORDERS]) == none
    small = units(values | {(1, 1): spread(29, 14.0)})
    assert decided([gain], small)[0] == "not_evaluated"
    assert decided([gain], allocations=None) == ("block", ("allocation_not_declared",))
    skewed = [{"old": 9, "new": 1}, {False: 1, True: 1}]
    assert decided([gain], allocations=skewed) == ("block", ("allocation_mismatch",))
    # Every unit is said to have got the new checkout.
    result = analyze(table, [gain], allocations=even, delivered=["late", None])
    assert result.decision.verdict == "not_evaluated"
    assert result.decision.reasons == ("delivered_other_arm",)
    got = {row.group: (row.as_assigned, row.other_arm, row.nothing) for row in result.delivered}
    assert got["checkout off, banner on"] == (0, 60, 0) and got["checkout on, banner on"] == (
        60,
        0,
        0,
    )
    unseen = table.with_columns(late=pl.lit(None, pl.String))
    result = analyze(unseen, [gain], allocations=even, delivered=["late", None])
    assert result.decision.verdict == "pass" and result.delivered[0].nothing == 60


def test_the_print_says_what_may_have_been_missed():
    values = {g: spread(60, 10.0) for g in GROUPS}
    result = analyze(units(values))
    line = next(line for line in repr(result).splitlines() if line.startswith("orders: "))
    assert f"{result.rows[-1].effect_upper:.4g}" in line and "no proof of none" in line
    shown = analyze(units(values | {(1, 1): spread(60, 20.0)}))
    assert "no proof" not in repr(shown)


# Tables


def test_who_is_counted_and_what_does_not_matter():
    alone = pl.DataFrame(
        {"checkout": ["new", None], "banner": [None, True], "orders": [1e9, None], "id": ["p", "q"]}
    )
    result = analyze(pl.concat([TABLE, alone.select(TABLE.columns)]))
    assert result.left_out == 2 and result.rows == analyze().rows
    same = analyze().rows[-1]
    for other in (
        TABLE.sample(fraction=1.0, shuffle=True, seed=1),
        TABLE.to_pandas(),
        TABLE.to_arrow(),
    ):
        row = analyze(other, unit="id").rows[-1]
        assert (row.effect, row.effect_lower) == pytest.approx(
            (same.effect, same.effect_lower), rel=1e-12
        )
    far = TABLE.with_columns((pl.col("orders") * 1024).round() / 1024)
    near, far = analyze(far).rows[-1], analyze(far.with_columns(pl.col("orders") + 1e12)).rows[-1]
    assert (far.effect, far.se) == pytest.approx((near.effect, near.se), rel=1e-9)
    stored = ibis.duckdb.connect().create_table("units", TABLE.to_arrow())
    row = analyze(stored, delivered=["checkout", None]).rows[-1]
    assert (row.effect, row.effect_lower) == pytest.approx(
        (same.effect, same.effect_lower), rel=1e-9
    )


def test_limited_values_are_those_limited_by_hand():
    limited = [incr.mean("orders", cap=14.0, floor=8.0)]
    by_hand = TABLE.with_columns(pl.col("orders").clip(8.0, 14.0))
    found = analyze(metrics=limited)
    assert found.rows == analyze(by_hand).rows
    assert [note.code for note in found.notes] == ["values_limited"] and "cut" in repr(found)
    given = ARMS | {"units": 300, "seed": 2, "runs": 50, "allocations": SHARES}
    planned = overlap.simulate(TABLE, metrics=limited, **given)
    assert planned.rows == overlap.simulate(by_hand, metrics=[ORDERS], **given).rows


CONFIG = {
    "protocol": 1,
    "revision": "r1",
    "experiments": [
        {
            "key": key,
            "enrollment_bps": rate,
            "arms": [{"key": "off", "weight_bps": 7000}, {"key": "on", "weight_bps": 3000}],
        }
        for key, rate in (("cart", 10_000), ("search", 8_000), ("price", 10_000))
    ],
    "layers": [
        {
            "key": "shop",
            "ranges": [
                {"experiment": "search", "start_bps": 0, "end_bps": 5_000},
                {"experiment": "price", "start_bps": 5_000, "end_bps": 10_000},
            ],
        }
    ],
}


def test_arms_worked_out_from_a_configuration():
    compiled = incr.assignment.compile(CONFIG)
    ids = [f"user-{n}" for n in range(3000)]
    table = pl.DataFrame({"id": ids, "y": spread(3000)})
    given = {"metrics": [incr.mean("y")], "unit": "id"}
    result = overlap.analyze(
        table, arms=["cart", "search"], controls=["off"] * 2, assignment=compiled, **given
    )
    cart = [one.arm for one in compiled.assign_all("cart", ids)]
    shop = compiled.assign_all("shop", ids)
    search = [one.arm if one.experiment == "search" else None for one in shop]
    drawn = table.with_columns(cart=pl.Series(cart), search=pl.Series(search, dtype=pl.String))
    shares = [{"off": 7, "on": 3}] * 2
    assert (
        result.rows
        == overlap.analyze(
            drawn, arms=["cart", "search"], controls=["off"] * 2, allocations=shares, **given
        ).rows
    )
    assert result.sample_ratio.finding == "consistent"
    names = ["cart", "search", "price"]
    found = overlap.scan(table, arms=names, controls=["off"] * 3, assignment=compiled, **given)
    lost = {(row.experiment, row.other) for row in found.rows if row.reason == "same_layer"}
    assert lost == {("search", "price"), ("price", "search")}
    with pytest.raises(incr.Unsupported):
        overlap.analyze(table, arms=names[1:], controls=["off"] * 2, assignment=compiled, **given)


# Many experiments


def test_a_scan_is_every_pair_on_the_units_in_both():
    draws = np.random.default_rng(8)
    size = 1500
    arms = {name: draws.random(size) < 0.5 for name in "abc"}
    y = 10 + arms["a"] - 2.0 * arms["a"] * arms["b"] + draws.normal(size=size)
    table = pl.DataFrame({name: np.where(on, "on", "off") for name, on in arms.items()} | {"y": y})
    inside = draws.random(size) < 0.6
    table = table.with_columns(c=pl.when(pl.Series(inside)).then("c"), d=pl.lit(None, pl.String))
    given = {"metrics": [incr.mean("y")]}
    result = overlap.scan(table, arms=list("abcd"), controls=["off"] * 4, **given)
    assert len(result.rows) == 3 * 12
    assert {row.confidence for row in result.rows if row.p_value} == {1 - 0.05 / 36}
    for one, other in (("a", "b"), ("c", "a")):
        want = overlap.analyze(
            table,
            arms=[one, other],
            controls=["off"] * 2,
            alpha=0.05 * 5 / 36,
            compare=everything_of(one, other),
            **given,
        )
        names = {"other off": f"{one} with {other} off", "other on": f"{one} with {other} on"}
        for row in result.rows:
            if (row.experiment, row.other) == (one, other):
                same = want.row(comparison=names.get(row.comparison, "interaction"))
                for name in (
                    "effect",
                    "effect_lower",
                    "effect_upper",
                    "lift",
                    "lift_lower",
                    "lift_upper",
                ):
                    assert getattr(row, name) == pytest.approx(getattr(same, name), rel=1e-9)
                assert row.n == same.n and (one != "c" or row.n <= inside.sum())
    assert {row.reason for row in result.rows if "d" in (row.experiment, row.other)} == {"no_units"}
    shown = [
        (row.experiment, row.other)
        for row in result.rows
        if row.comparison == "interaction" and row.finding == "lower"
    ]
    assert shown == [("a", "b"), ("b", "a")]
    hidden = [
        max(abs(row.effect_lower), abs(row.effect_upper))
        for row in result.rows
        if row.comparison == "interaction" and row.finding == "inconclusive"
    ]
    assert result.to_frame().width == 12
    mirrored = table.with_columns(-pl.col("y"))
    for one in (result, overlap.scan(mirrored, arms=list("abcd"), controls=["off"] * 4, **given)):
        (line,) = (line for line in repr(one).splitlines() if "2 interactions are" in line)
        assert f"as large as {max(hidden):.4g}" in line
    of_c = overlap.scan(table, arms=list("abcd"), controls=["off"] * 4, experiment="c", **given)
    assert {(row.experiment, row.confidence) for row in of_c.rows if row.p_value} == {
        ("c", 1 - 0.05 / 9)
    }
    assert of_c.decision.verdict == "not_evaluated"


def everything_of(one, other):
    return [
        f"{one} with {other} off",
        f"{one} with {other} on",
        f"{other} with {one} off",
        "both",
        "interaction",
    ]


# Planning


IMAGINED = units(
    {
        g: at + np.array([-6.0, -2.0, 2.0, 6.0])
        for g, at in zip(GROUPS, (10, 11, 13, 12), strict=True)
    }
)
PLANNED = {
    "allocations": [{"old": 80, "new": 20}, {False: 90, True: 10}],
    "metrics": [ORDERS],
    **ARMS,
}


def test_planning_repeats_the_published_example():
    found = overlap.simulate(IMAGINED, units=1200, seed=321, **PLANNED)
    (row,) = found.rows
    assert (row.true_effect, row.chance, row.ready, row.chance_of) == (-2.0, 0.068, 0.132, "power")
    ends = stats.binomtest(136, 2000).proportion_ci(method="exact")
    assert (row.chance_lower, row.chance_upper) == pytest.approx(tuple(ends))
    assert list(found.expected.values()) == [864, 216, 96, 24] and found.launches is None


def test_planning_agrees_with_analyzing_drawn_experiments():
    """The share of 300 drawn tables in which `analyze` finds it, within four simulation errors."""
    metrics = [incr.mean("orders", role="primary", better="higher")]
    shares = [{"old": 1, "new": 1}, {False: 2, True: 1}]
    given = {
        "metrics": metrics,
        "compare": ["both", "checkout with banner on"],
        "allocations": shares,
    }
    found = overlap.simulate(IMAGINED, units=240, seed=4, runs=1500, **(PLANNED | given))
    both, other = (next(r for r in found.rows if r.comparison == name) for name in given["compare"])
    assert found.launches == both.chance and both.chance_of == "power"
    assert (other.chance_of, other.true_effect) == ("false_alarm", -1.0) and other.chance < 0.02
    draws, hits = np.random.default_rng(9), 0
    for _ in range(300):
        a, b = draws.random(240) < 0.5, draws.random(240) < 1 / 3
        mean = np.array([10.0, 11.0, 13.0, 12.0])[a + 2 * b]
        table = units(
            {
                g: (mean + draws.choice([-6, -2, 2, 6], 240))[(a == g[0]) & (b == g[1])]
                for g in GROUPS
            }
        )
        hits += (
            analyze(table, metrics, compare=given["compare"]).row(comparison="both").finding
            == "better"
        )
    assert hits / 300 == pytest.approx(both.chance, abs=4 * math.sqrt(0.25 / 300 + 0.25 / 1500))


def test_planning_with_no_effect_counts_false_alarms():
    # The groups' averages differ in their last digit.
    same = units({g: [0.1, 0.2, 0.7] * many for many, g in enumerate(GROUPS, 1)})
    (row,) = overlap.simulate(same, units=2000, seed=1, **PLANNED).rows
    assert row.chance_of == "false_alarm" and row.true_effect == 0.0
    assert row.chance_lower < 0.05 < row.chance_upper + 0.01


# Refusals

THIRD = TABLE.with_columns(
    checkout=pl.when(pl.col("orders") > 12).then(pl.lit("other")).otherwise("checkout")
)
REFUSED = {
    "one experiment": ({"arms": ["checkout"], "controls": ["old"]}, "invalid_option", "arms"),
    "six": ({"arms": list("abcdef"), "controls": ["x"] * 6}, "invalid_option", "arms"),
    "twice": ({"arms": ["banner"] * 2}, "invalid_option", "arms"),
    "one control": ({"controls": ["old"]}, "invalid_option", "controls"),
    "no control": ({"controls": ["old", None]}, "invalid_option", "controls"),
    "no column": ({"arms": ["checkout", "banners"]}, "unknown_column", "arms"),
    "control": ({"controls": ["old", "off"]}, "unknown_control", "controls"),
    "third arm": ({"data": THIRD}, "unsupported", "arms"),
    "one arm": ({"data": TABLE.filter(~pl.col("banner"))}, "too_few_arms", "arms"),
    "nobody": ({"data": TABLE.head(0), "allocations": SHARES}, "too_few_arms", "data"),
    "share": ({"allocations": [SHARES[0], {False: 1, "on": 1}]}, "undeclared_arm", "allocations"),
    "shares": ({"allocations": [{"old": 1}, SHARES[1]]}, "invalid_option", "allocations"),
    "arm metric": ({"metrics": [incr.mean("banner")]}, "conflicting_option", "metrics"),
    "ratio": ({"metrics": [incr.ratio("orders", "orders", name="r")]}, "unsupported", "metrics"),
    "covariate": ({"metrics": [incr.mean("orders", covariate="id")]}, "unsupported", "covariate"),
    "margin": (
        {"metrics": [incr.mean("orders", better="higher", margin_lift=0.1)]},
        "unsupported",
        "margin_lift",
    ),
    "comparison": ({"compare": ["all"]}, "invalid_option", "compare"),
    "comparisons": ({"compare": "both"}, "invalid_option", "compare"),
    "nothing": ({"compare": []}, "invalid_option", "compare"),
    "its metric": ({"compare": {"visits": ["both"]}}, "unknown_metric", "compare"),
    "planned": ({"compare": ["checkout with banner as planned"]}, "missing_option", "allocations"),
    "delivered": ({"delivered": ["got", None]}, "unknown_column", "delivered"),
    "units": ({"unit": "checkout"}, "duplicate_units", "unit"),
    "null": (
        {"data": TABLE.with_columns(orders=pl.lit(None, pl.Float64))},
        "missing_values",
        "metrics",
    ),
}


@pytest.mark.parametrize("name", REFUSED)
def test_refusals(name):
    given, code, field = REFUSED[name]
    with pytest.raises(incr.IncrError) as caught:
        analyze(**given)
    for error in (caught.value, pickle.loads(pickle.dumps(caught.value))):
        assert (error.code, error.field) == (code, field) and error.route


@pytest.mark.parametrize(
    ("given", "code", "field"),
    [
        ({"metrics": [incr.mean("orders", role="secondary")]}, "unsupported", "role"),
        ({"experiment": "search"}, "invalid_option", "experiment"),
        ({"assignment": incr.assignment.compile(CONFIG)}, "invalid_option", "arms"),
    ],
)
def test_refusals_of_a_scan(given, code, field):
    with pytest.raises(incr.IncrError) as caught:
        overlap.scan(TABLE, **({"metrics": [ORDERS]} | ARMS | given))
    assert (caught.value.code, caught.value.field) == (code, field) and caught.value.route


@pytest.mark.parametrize(
    ("given", "code", "field"),
    [
        ({"units": 0}, "out_of_range", "units"),
        ({"allocations": None}, "missing_option", "allocations"),
        ({"data": IMAGINED.head(12)}, "too_few_arms", "data"),
        (
            {
                "metrics": [incr.mean("orders", missing="skip")],
                "data": IMAGINED.with_columns(pl.col("orders").replace(4.0, None)),
            },
            "missing_values",
            "metrics",
        ),
    ],
)
def test_refusals_of_planning(given, code, field):
    with pytest.raises(incr.IncrError) as caught:
        overlap.simulate(**({"data": IMAGINED, "units": 100, "seed": 1} | PLANNED | given))
    assert (caught.value.code, caught.value.field) == (code, field) and caught.value.route


def test_one_row_by_its_keys():
    result = analyze()
    assert result.row(metric="orders", comparison="both") is result.rows[4]
    for keys in ({}, {"comparison": "neither"}, {"arm": "new"}):
        with pytest.raises(incr.InvalidArgument):
            result.row(**keys)
    assert result.to_frame("groups")["units"].to_list() == [90, 120, 40, 65]
    assert result.to_frame(detail="full", backend="pandas").shape == (6, 22)
