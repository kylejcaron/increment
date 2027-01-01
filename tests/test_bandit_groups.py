"""A condition on a unit's properties, and whether a unit meets it."""

import datetime
import hashlib
import json
import sys
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy.stats import chi2

import increment as incr
from increment.assignment import bandit_weights
from increment.assignment.conditions import key_of, meets

ABSENT = object()

PRO = ["pro"]
TRUE = ["true"]
FROM_6 = {"at_least": 6.0}
FROM_1 = {"at_least": 1.0}
UNDER_1 = {"below": 1.0}
UNDER_6 = {"below": 6.0}


@pytest.mark.parametrize(
    ("condition", "value", "expected"),
    [
        (PRO, "pro", True),
        *[(PRO, value, False) for value in ["Pro", None, ABSENT, ["pro"], 3]],
        *[(TRUE, value, True) for value in [True, np.bool_(True), "true"]],
        *[(TRUE, value, False) for value in [False, 1, 1.0]],
        *[(FROM_6, value, True) for value in [6, 12.5, np.int64(12), Decimal("6")]],
        *[(FROM_6, value, False) for value in [5.999, "12", float("nan"), float("inf"), 10**400]],
        *[(FROM_6, np.timedelta64(7, unit), False) for unit in ["D", "ns"]],
        (FROM_1, True, True),
        *[(UNDER_1, value, True) for value in [False, -1e300]],
        (UNDER_6, 6, False),
    ],
)
def test_whether_a_unit_meets_a_condition(condition, value, expected):
    properties = {} if value is ABSENT else {"property": value}

    assert meets({"property": condition}, properties) is expected


def test_any_name_is_a_name_of_a_property():
    when = {"__proto__": PRO, "constructor": FROM_6}

    assert meets(when, {"__proto__": "pro", "constructor": 7}) is True
    assert meets(when, {"__proto__": "pro"}) is False


def test_the_key_of_a_condition_names_its_properties_in_the_given_order():
    when = {"visits": {"at_least": 6.0, "below": 9.0}, "plan": ["pro"]}

    assert key_of(when, ["plan", "visits"]) == "plan=pro & 6<=visits<9"


def cell(n, yes):
    """n units of which `yes` say yes: the ones first, then zeros."""
    return [1] * yes + [0] * (n - yes)


def rate(n, successes):
    return {"n": n, "successes": successes}


# Arm a converts 600 of 4,000 and arm b 1,200 of 4,000, whatever the plan.
PLANS = [("free", "a", 200), ("free", "b", 400), ("pro", "a", 400), ("pro", "b", 800)]
ROWS = {"id": [], "plan": [], "arm": [], "y": []}
for at, (plan, arm, yes) in enumerate(PLANS):
    ROWS["id"] += range(2000 * at, 2000 * (at + 1))
    ROWS["plan"] += [plan] * 2000
    ROWS["arm"] += [arm] * 2000
    ROWS["y"] += cell(2000, yes)
TABLE = pl.DataFrame(ROWS)
SAID = {"arm": "arm", "unit": "id", "metrics": [incr.conversion("y")], "maximize": "y"}


def test_vary_by_a_property_with_no_groups_gives_the_call_without_it():
    plain = bandit_weights(TABLE, **SAID)
    varied = bandit_weights(TABLE, **SAID, vary_by=["plan"])

    assert varied == plain
    assert varied.to_dict() == plain.to_dict()
    assert varied.vary_by == ("plan",) and varied.unit == "id"
    assert varied.segments == ()
    assert varied.for_unit({"plan": "free"}) is varied


@pytest.mark.parametrize("properties", [3, ["plan"]])
def test_properties_that_are_no_mapping_are_refused(properties):
    varied = bandit_weights(TABLE, **SAID, vary_by=["plan"])

    with pytest.raises(incr.IncrementError) as caught:
        varied.for_unit(properties)
    assert (caught.value.code, caught.value.field) == ("invalid_option", "properties")
    assert caught.value.route


def test_the_unit_is_the_ids_column_of_a_table_and_none_of_a_mapping():
    sums = {"a": {"y": rate(4000, 600)}, "b": {"y": rate(4000, 1200)}}

    assert bandit_weights(TABLE, **SAID).unit == "id"
    assert bandit_weights(sums, maximize="y").unit is None


def test_vary_by_beside_sums_or_a_summary_is_refused():
    sums = {"a": {"y": rate(4000, 600)}, "b": {"y": rate(4000, 1200)}}
    summary = incr.summarize(TABLE, arm="arm", unit="id", metrics=[incr.conversion("y")])

    for arms in (sums, summary):
        with pytest.raises(incr.IncrementError) as caught:
            bandit_weights(arms, maximize="y", vary_by=["plan"])
        assert (caught.value.code, caught.value.field) == ("unsupported", "vary_by")
        assert caught.value.route


def test_vary_by_refuses_a_date():
    dates = TABLE.with_columns(day=pl.lit("2026-01-01").str.to_date())
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(dates, **SAID, vary_by=["day"])
    assert (caught.value.code, caught.value.field) == ("unsupported", "vary_by")
    assert caught.value.route


def test_vary_by_refuses_dates_held_as_objects():
    """Read as text they would name groups that no date passed to `for_unit` is in."""
    table = TABLE.to_pandas()
    days = [datetime.date(2026, 1, 1 + k % 2) for k in range(table.shape[0])]
    table["day"] = pd.Series(days, dtype=object)
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(table, **SAID, vary_by=["day"])
    assert (caught.value.code, caught.value.field) == ("unsupported", "vary_by")
    assert "days" in caught.value.route


@pytest.mark.parametrize("cells", [[7, "b"], [True, 7, False, 3]])
def test_vary_by_refuses_a_column_that_mixes_kinds_of_value(cells):
    table = frame(
        [
            ("free", "a", 200, 40),
            ("free", "b", 200, 120),
            ("pro", "a", 200, 120),
            ("pro", "b", 200, 40),
        ]
    ).to_pandas()
    table["mix"] = pd.Series([cells[k % len(cells)] for k in range(table.shape[0])], dtype=object)

    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(table, **SAID, vary_by=["mix"])
    assert (caught.value.code, caught.value.field) == ("unsupported", "vary_by")
    assert caught.value.route


def priced(low, high, scale):
    """A table of two prices as decimals: arm a leads at the low one, arm b at the high one."""
    rows = {"arm": [], "price": [], "y": []}
    for price, arm, yes in ((low, "a", 100), (low, "b", 20), (high, "a", 20), (high, "b", 100)):
        rows["arm"] += [arm] * 200
        rows["price"] += [Decimal(price)] * 200
        rows["y"] += cell(200, yes)
    table = pl.DataFrame(rows, schema_overrides={"price": pl.Decimal(scale=scale)})
    return table.with_row_index("id")


@pytest.mark.parametrize(("low", "cut", "scale"), [("0.56", "0.57", 2), ("3.77", "3.78", 18)])
def test_a_decimal_property_is_read_as_the_nearest_float(library, low, cut, scale):
    table = priced(low, cut, scale)
    floats = table.with_columns(price=pl.Series([float(one) for one in table["price"]]))
    wanted = bandit_weights(floats, **SAID, vary_by=["price"])
    found = bandit_weights(library(table), **SAID, vary_by=["price"])

    assert [group.units for group in wanted.segments] == [400, 400]
    assert found.to_dict() == wanted.to_dict()
    for value in (Decimal(cut), float(cut)):
        group = found.for_unit({"price": value})
        assert group.segment == f"price>={cut}" and leader(group) == "b"


def test_a_fraction_among_decimals_is_refused_as_no_number():
    values = [Fraction(1, 3)] + [Decimal("0.57")] * (TABLE.height - 1)
    table = TABLE.to_pandas().assign(price=values)

    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(table, **SAID, vary_by=["price"])
    assert (caught.value.code, caught.value.field) == ("not_numeric", "metrics")


def alternating(low, high, n):
    """n values, low and high in turn."""
    return [low if i % 2 == 0 else high for i in range(n)]


def costed(cells):
    """A table from (plan, arm, costs) cells: one unit for each cost."""
    rows = {"id": [], "plan": [], "arm": [], "cost": []}
    for plan, arm, costs in cells:
        first = len(rows["id"])
        rows["id"] += range(first, first + len(costs))
        rows["plan"] += [plan] * len(costs)
        rows["arm"] += [arm] * len(costs)
        rows["cost"] += costs
    return pl.DataFrame(rows)


def barred(cells):
    """A table from (plan, arm, costs, clean) cells: a unit for each cost, `clean` of them clean."""
    table = costed([(plan, arm, costs) for plan, arm, costs, _ in cells])
    clean = [flag for _, _, costs, yes in cells for flag in cell(len(costs), yes)]
    return table.with_columns(clean=pl.Series(clean))


COST = {"arm": "arm", "unit": "id", "metrics": [incr.mean("cost")], "minimize": "cost"}


def test_a_number_needs_thirty_results_on_each_side():
    def cells(pro):
        return [
            ("free", "a", alternating(1.0, 1.2, 200)),
            ("free", "b", alternating(2.0, 2.2, 200)),
            ("pro", "a", alternating(2.0, 2.2, pro)),
            ("pro", "b", alternating(1.0, 1.2, pro)),
        ]

    short = bandit_weights(costed(cells(29)), **COST, vary_by=["plan"])
    assert short.segments == ()
    full = bandit_weights(costed(cells(30)), **COST, vary_by=["plan"])
    assert [one.segment for one in full.segments] == ["plan=free", "plan=pro"]


def test_results_with_no_spread_do_not_divide_by_zero():
    cells = [
        ("free", "a", [1.0] * 200),
        ("free", "b", alternating(2.0, 2.2, 200)),
        ("pro", "a", [1.0] * 200),
        ("pro", "b", alternating(2.0, 2.2, 200)),
    ]
    plain = bandit_weights(costed(cells), **COST)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        varied = bandit_weights(costed(cells), **COST, vary_by=["plan"])

    assert varied.segments == ()
    assert varied == plain


def test_an_arm_with_no_spread_on_a_side_is_tested_at_the_floor():
    cells = [
        ("free", "a", [1.0] * 50),
        ("free", "b", [2.0] * 50),
        ("pro", "a", [2.0] * 50),
        ("pro", "b", [1.0] * 50),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w = bandit_weights(costed(cells), **COST, vary_by=["plan"])

    assert [one.segment for one in w.segments] == ["plan=free", "plan=pro"]
    assert leader(w.for_unit({"plan": "free"})) == "a"
    assert leader(w.for_unit({"plan": "pro"})) == "b"


def test_costs_that_differ_only_by_rounding_make_no_group():
    """0.1 + 0.2 is 0.30000000000000004: the plans' costs differ by rounding and nothing else."""
    rounded = 0.1 + 0.2
    table = barred(
        [
            ("free", "a", [0.3] * 200, 181),
            ("free", "b", [rounded] * 200, 180),
            ("pro", "a", [rounded] * 200, 180),
            ("pro", "b", [0.3] * 200, 181),
        ]
    )

    assert bandit_weights(table, **BAR, vary_by=["plan"]).segments == ()


def bar_table(hard, hard_a, hard_b):
    """Easy: 190 of 200 clean for a, 194 for b.
    Hard: `hard` units an arm, `hard_a` and `hard_b` clean."""
    cells = [
        ("easy", "a", 200, 190),
        ("easy", "b", 200, 194),
        ("hard", "a", hard, hard_a),
        ("hard", "b", hard, hard_b),
    ]
    rows = {"id": [], "kind": [], "arm": [], "cost": [], "clean": []}
    for kind, arm, n, clean in cells:
        first = len(rows["id"])
        rows["id"] += range(first, first + n)
        rows["kind"] += [kind] * n
        rows["arm"] += [arm] * n
        rows["cost"] += alternating(0.9, 1.1, n) if arm == "a" else alternating(8.9, 9.1, n)
        rows["clean"] += cell(n, clean)
    return pl.DataFrame(rows)


BAR = {
    "arm": "arm",
    "unit": "id",
    "metrics": [incr.mean("cost"), incr.conversion("clean")],
    "minimize": "cost",
    "require": {"clean": {"at_least": 0.90}},
}


def test_a_bar_that_differs_by_group_is_found():
    """On hard units 60% of a's are clean and 97% of b's, so b leads hard; a leads easy.

    The short table has 48% of a's hard units clean.
    """
    for hard, hard_a, hard_b in [(200, 120, 194), (25, 12, 24)]:
        w = bandit_weights(bar_table(hard, hard_a, hard_b), **BAR, vary_by=["kind"])

        assert [one.segment for one in w.segments] == ["kind=easy", "kind=hard"]
        assert leader(w.for_unit({"kind": "easy"})) == "a"
        assert leader(w.for_unit({"kind": "hard"})) == "b"


def test_the_chance_of_a_bar_split_is_doubled_before_the_limit():
    """Hard: a 168 of 200 clean, b 192.
    The bar's chance is 0.0062 by hand; doubled, 0.0124 is over 0.01."""
    table = bar_table(200, 168, 192)
    bar_chance = chance_of_split(table.with_columns(y=pl.col("clean")), "kind")

    assert bar_chance == pytest.approx(0.0062, abs=1e-4)
    assert 2 * bar_chance > 0.01
    assert bandit_weights(table, **BAR, vary_by=["kind"]).segments == ()


def test_a_bar_does_not_hide_a_cost_that_flips_by_group():
    """Both arms clear the bar on 190 of 200 units in each group; only the cost flips."""
    table = barred(
        [
            ("easy", "a", alternating(1.0, 1.2, 200), 190),
            ("easy", "b", alternating(2.0, 2.2, 200), 190),
            ("hard", "a", alternating(2.0, 2.2, 200), 190),
            ("hard", "b", alternating(1.0, 1.2, 200), 190),
        ]
    )
    w = bandit_weights(table, **BAR, vary_by=["plan"])

    assert [one.segment for one in w.segments] == ["plan=easy", "plan=hard"]
    assert leader(w.for_unit({"plan": "easy"})) == "a"
    assert leader(w.for_unit({"plan": "hard"})) == "b"


def frame(cells, labels=None):
    """A table from (plan, arm, n, yes) cells.
    With `labels`, a text column `noise` is dealt in turn."""
    rows = {"id": [], "plan": [], "arm": [], "y": []}
    if labels:
        rows["noise"] = []
    for plan, arm, n, yes in cells:
        first = len(rows["id"])
        rows["id"] += range(first, first + n)
        rows["plan"] += [plan] * n
        rows["arm"] += [arm] * n
        rows["y"] += cell(n, yes)
        if labels:
            dealt = [i % labels for i in range(yes)] + [i % labels for i in range(n - yes)]
            rows["noise"] += [f"label {k}" for k in dealt]
    return pl.DataFrame(rows)


def chance_of_split(table, prop, *, naive=False):
    """The chance of Cochran's Q over the arms, by hand: `prop`'s first value against the second.

    With `naive`, plain averages whose variance comes from `(successes + 0.5) / (n + 1)`.
    """
    left, right = sorted(table[prop].unique().to_list())
    d, v = [], []
    for arm in sorted(table["arm"].unique().to_list()):
        p, s2 = [], []
        for value in (left, right):
            side = table.filter((pl.col(prop) == value) & (pl.col("arm") == arm))["y"]
            n, y = side.len(), side.sum()
            if naive:
                q = (y + 0.5) / (n + 1)
                p.append(y / n)
                s2.append(q * (1 - q) / n)
            else:
                q = (y + 1) / (n + 2)
                p.append(q)
                s2.append(q * (1 - q) / (n + 2))
        d.append(p[0] - p[1])
        v.append(s2[0] + s2[1])
    d, w = np.array(d), 1 / np.array(v)
    mean = (w * d).sum() / w.sum()
    return chi2.sf((w * (d - mean) ** 2).sum(), len(d) - 1)


FLIPPED = frame(
    [("free", "a", 200, 40), ("free", "b", 200, 120), ("pro", "a", 200, 120), ("pro", "b", 200, 40)]
)


def test_each_group_has_the_weights_of_its_own_results():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])

    assert [(one.segment, one.when, one.units) for one in w.segments] == [
        ("plan=free", {"plan": ["free"]}, 400),
        ("plan=pro", {"plan": ["pro"]}, 400),
    ]
    free = bandit_weights({"a": {"y": rate(200, 40)}, "b": {"y": rate(200, 120)}}, maximize="y")
    assert w.segments[0].arms == free.arms and w.segments[0].expected == free.expected
    even = {"a": {"y": rate(400, 160)}, "b": {"y": rate(400, 160)}}
    assert w.arms == bandit_weights(even, maximize="y").arms
    assert w.for_unit({"plan": "free"}).segment == "plan=free"
    for nobody in ({}, {"plan": "team"}, {"plan": None}, {"plan": 3}):
        assert w.for_unit(nobody) is w


def test_a_property_that_moves_every_arm_alike_makes_no_group():
    # free: a 200 of 2,000, b 400 of 2,000; pro: a 400 of 2,000, b 800 of 2,000
    assert chance_of_split(TABLE, "plan") < 1e-6  # step 3 alone would split
    assert bandit_weights(TABLE, **SAID, vary_by=["plan"]) == bandit_weights(TABLE, **SAID)


def test_two_arms_with_ten_results_on_each_side_are_needed():
    cells = [("free", "a", 200, 20), ("free", "b", 200, 180), ("pro", "a", 10, 10)]
    nine = frame([*cells, ("pro", "b", 9, 0)])
    ten = frame([*cells, ("pro", "b", 10, 0)])

    assert bandit_weights(nine, **SAID, vary_by=["plan"]).segments == ()
    w = bandit_weights(ten, **SAID, vary_by=["plan"])
    assert [one.segment for one in w.segments] == ["plan=free", "plan=pro"]


def test_no_yes_on_a_thin_side_is_no_evidence():
    thin = frame(
        [
            ("free", "a", 1500, 300),
            ("free", "b", 1500, 300),
            ("pro", "a", 11, 0),
            ("pro", "b", 300, 60),
        ]
    )

    # the plain averages would split, at about 0.003; step 3 does not, at about 0.11
    assert chance_of_split(thin, "plan", naive=True) == pytest.approx(0.003, abs=0.001)
    assert chance_of_split(thin, "plan") == pytest.approx(0.11, abs=0.01)
    assert bandit_weights(thin, **SAID, vary_by=["plan"]).segments == ()


def test_an_arm_with_no_results_yet_does_not_undo_the_groups():
    table = frame(
        [
            ("free", "a", 2000, 160),
            ("free", "b", 2000, 280),
            ("pro", "a", 2000, 280),
            ("pro", "b", 2000, 160),
        ]
    )
    design = incr.Randomized(allocation={"a": 1, "b": 1, "new": 1})

    w = bandit_weights(table, **SAID, vary_by=["plan"], design=design)

    for one in w.segments:  # the arm with no results would join the two groups
        assert max(one.chance_right_pick, key=one.chance_right_pick.get) == "new"
    plain = bandit_weights(table, **SAID, vary_by=["plan"])
    assert [one.segment for one in w.segments] == ["plan=free", "plan=pro"]
    assert [one.segment for one in plain.segments] == ["plan=free", "plan=pro"]


def leader(group):
    return max(group.arms, key=lambda arm: arm["weight_bps"])["key"]


def test_a_side_is_led_by_the_arm_that_leads_among_the_arms_with_results_there():
    """On free, c leads. On pro, c has five results, too few to lead: a does, and the sides part."""
    cells = [
        ("free", "a", 10, 5),
        ("free", "b", 1000, 520),
        ("free", "c", 1000, 600),
        ("pro", "a", 1000, 600),
        ("pro", "b", 1000, 200),
        ("pro", "c", 5, 2),
    ]
    w = bandit_weights(frame(cells), **SAID, vary_by=["plan"])

    assert [one.segment for one in w.segments] == ["plan=free", "plan=pro"]
    assert leader(w.for_unit({"plan": "free"})) == "c"
    assert leader(w.for_unit({"plan": "pro"})) == "a"


def test_an_arm_with_too_few_results_on_a_side_does_not_lead_it():
    """c has nine results on free, below OWN, so b leads both sides and the plan makes no group."""
    cells = [
        ("free", "a", 2000, 200),
        ("free", "b", 2000, 400),
        ("free", "c", 9, 9),
        ("pro", "a", 2000, 400),
        ("pro", "b", 2000, 800),
        ("pro", "c", 2000, 300),
    ]
    free = {"a": {"y": rate(2000, 200)}, "b": {"y": rate(2000, 400)}, "c": {"y": rate(9, 9)}}
    chance = bandit_weights(free, maximize="y").chance_right_pick
    assert max(chance, key=chance.get) == "c"  # among all three, c would lead free

    assert bandit_weights(frame(cells), **SAID, vary_by=["plan"]).segments == ()


def test_two_sides_join_only_when_the_arm_leading_both_leads_them_together():
    """On plan a, B has 0.90 to A's 0.70; on b, 0.13 to 0.10. Pooled, A has 0.645 and B 0.20."""
    table = frame(
        [
            ("a", "A", 2000, 1400),
            ("a", "B", 200, 180),
            ("b", "A", 200, 20),
            ("b", "B", 2000, 260),
        ]
    )
    w = bandit_weights(table, **SAID, vary_by=["plan"])

    assert [one.segment for one in w.segments] == ["plan=a", "plan=b"]
    for one in w.segments:
        assert shares(one)["B"] > shares(one)["A"]
    assert w.arms == bandit_weights(table, **SAID).arms


def test_a_group_on_one_property_is_named_by_every_value_on_its_side():
    cells = [
        ("free", "a", 200, 40),
        ("free", "b", 200, 120),
        ("team", "a", 200, 40),
        ("team", "b", 200, 120),
        ("pro", "a", 200, 120),
        ("pro", "b", 200, 40),
    ]
    w = bandit_weights(frame(cells), **SAID, vary_by=["plan"])

    assert [one.segment for one in w.segments] == ["plan=pro", "plan=free|team"]
    assert w.segments[1].when == {"plan": ["free", "team"]}
    assert w.for_unit({"plan": "team"}).segment == "plan=free|team"


def two_properties(cells):
    """A table from (plan, os, arm, n, yes) cells, as `frame` makes one from (plan, arm, n, yes)."""
    rows = {"id": [], "plan": [], "os": [], "arm": [], "y": []}
    for plan, os_, arm, n, yes in cells:
        first = len(rows["id"])
        rows["id"] += range(first, first + n)
        rows["plan"] += [plan] * n
        rows["os"] += [os_] * n
        rows["arm"] += [arm] * n
        rows["y"] += cell(n, yes)
    return pl.DataFrame(rows)


def test_a_group_on_two_properties_names_both_in_the_order_given():
    cells = [
        ("free", "web", "a", 200, 40),
        ("free", "web", "b", 200, 120),
        ("free", "app", "a", 200, 40),
        ("free", "app", "b", 200, 120),
        ("pro", "web", "a", 200, 160),
        ("pro", "web", "b", 200, 20),
        ("pro", "app", "a", 200, 60),
        ("pro", "app", "b", 200, 100),
    ]
    w = bandit_weights(two_properties(cells), **SAID, vary_by=["os", "plan"])

    assert [one.segment for one in w.segments] == [
        "plan=free",
        "os=app & plan=pro",
        "os=web & plan=pro",
    ]
    assert w.for_unit({"plan": "pro", "os": "web"}).segment == "os=web & plan=pro"
    assert w.for_unit({"plan": "pro"}) is w


def test_the_limit_counts_every_split_tested():
    cells = [
        ("free", "a", 400, 100),
        ("free", "b", 400, 128),
        ("pro", "a", 400, 128),
        ("pro", "b", 400, 100),
    ]
    p = chance_of_split(frame(cells), "plan")
    assert p < 0.01 <= 7 * p  # the plan split alone grows; with six more splits tested, it does not

    keys = ["plan=free", "plan=pro"]
    assert [
        one.segment for one in bandit_weights(frame(cells), **SAID, vary_by=["plan"]).segments
    ] == keys
    six = bandit_weights(frame(cells, labels=6), **SAID, vary_by=["plan", "noise"])
    assert six.segments == ()
    many = bandit_weights(frame(cells, labels=400), **SAID, vary_by=["plan", "noise"])
    assert [one.segment for one in many.segments] == keys


def test_the_record_lists_the_groups_and_the_revision_names_them():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])
    record = w.to_dict()

    assert [(one["segment"], one["when"]) for one in record["segments"]] == [
        ("plan=free", {"plan": ["free"]}),
        ("plan=pro", {"plan": ["pro"]}),
    ]
    rule = {
        "arms": record["arms"],
        "even_bps": 1000,
        "steered": record["steered"],
        "segments": [
            {"key": one.segment, "when": one.when, "arms": one.arms, "steered": one.steered}
            for one in w.segments
        ],
    }
    text = json.dumps(rule, ensure_ascii=False, separators=(",", ":"))
    assert w.revision == "bandit-" + hashlib.sha256(text.encode()).hexdigest()[:16]
    assert w.revision != bandit_weights(FLIPPED, **SAID).revision


def test_equal_groups_have_one_revision_whatever_order_they_were_cut_in():
    def visits(low, high):
        return planned(
            [
                ("all", 1, "a", 2000, low[0]),
                ("all", 1, "b", 2000, low[1]),
                ("all", 2, "a", 2000, 200),
                ("all", 2, "b", 2000, 1800),
                ("all", 3, "a", 2000, high[0]),
                ("all", 3, "b", 2000, high[1]),
            ]
        )

    p = bandit_weights(visits((1900, 100), (1400, 600)), **SAID, vary_by=["visits"])
    q = bandit_weights(visits((1400, 600), (1900, 100)), **SAID, vary_by=["visits"])

    assert [(one.segment, one.when) for one in p.segments] == [
        (one.segment, one.when) for one in q.segments
    ]
    assert p.revision == q.revision


def test_two_splits_at_zero_chance_do_not_depend_on_the_order_of_vary_by():
    """os flips the leader and plan only changes the gap: both splits' chances underflow to 0."""
    rows = {"id": [], "plan": [], "os": [], "arm": [], "cost": []}
    for plan, gap in (("free", 0.2), ("pro", 1.5)):
        for os_, flip in (("app", 2.0), ("web", -2.0)):
            for arm, sign in (("a", -1), ("b", 1)):
                centre = 10 + sign * (gap + flip) / 2  # b costs gap + flip more than a
                first = len(rows["id"])
                rows["id"] += range(first, first + 2000)
                rows["plan"] += [plan] * 2000
                rows["os"] += [os_] * 2000
                rows["arm"] += [arm] * 2000
                rows["cost"] += alternating(centre - 0.1, centre + 0.1, 2000)
    table = pl.DataFrame(rows)

    for order in (["os", "plan"], ["plan", "os"]):
        w = bandit_weights(table, **COST, vary_by=order)
        assert [one.segment for one in w.segments] == ["os=app", "os=web"]


def planned(cells):
    """A table from (plan, visits, arm, n, yes) cells: visits is a number."""
    rows = {"id": [], "plan": [], "visits": [], "arm": [], "y": []}
    for plan, visits, arm, n, yes in cells:
        first = len(rows["id"])
        rows["id"] += range(first, first + n)
        rows["plan"] += [plan] * n
        rows["visits"] += [visits] * n
        rows["arm"] += [arm] * n
        rows["y"] += cell(n, yes)
    return pl.DataFrame(rows)


PLANNED = [
    ("free", 2, "a", 2000, 600),
    ("free", 2, "b", 2000, 400),
    ("free", 8, "a", 2000, 600),
    ("free", 8, "b", 2000, 400),
    ("pro", 2, "a", 2000, 600),
    ("pro", 2, "b", 2000, 400),
    ("pro", 8, "a", 2000, 600),
    ("pro", 8, "b", 2000, 760),
]


def test_two_properties_together_are_found():
    w = bandit_weights(planned(PLANNED), **SAID, vary_by=["plan", "visits"])

    assert [one.segment for one in w.segments] == [
        "plan=free",
        "plan=pro & visits<8",
        "plan=pro & visits>=8",
    ]
    unit = w.for_unit({"plan": "pro", "visits": 12})
    assert unit.when == {"plan": ["pro"], "visits": {"at_least": 8.0}}
    assert unit.segment == "plan=pro & visits>=8"


def by_visits(values, yes, n=100):
    """A table of `n` units an arm at each value of `visits`; `yes(value, arm)` of them say yes."""
    rows = {"id": [], "visits": [], "arm": [], "y": []}
    for value in values:
        for arm in ("a", "b"):
            first = len(rows["id"])
            rows["id"] += range(first, first + n)
            rows["visits"] += [value] * n
            rows["arm"] += [arm] * n
            rows["y"] += cell(n, yes(value, arm))
    return pl.DataFrame(rows)


def flips_at(cut):
    """Arm a says yes 20 times in 100 below the cut and 50 from it; arm b the other way round."""
    return lambda value, arm: (
        (20 if arm == "a" else 50) if value < cut else (50 if arm == "a" else 20)
    )


def test_a_number_of_few_values_is_cut_at_a_value():
    w = bandit_weights(by_visits(range(1, 11), flips_at(6)), **SAID, vary_by=["visits"])

    assert [one.segment for one in w.segments] == ["visits<6", "visits>=6"]


def test_a_cut_at_minus_zero_is_named_zero():
    w = bandit_weights(by_visits([-1.0, -0.0, 1.0], flips_at(-0.0)), **SAID, vary_by=["visits"])

    assert [one.segment for one in w.segments] == ["visits<0", "visits>=0"]


def test_a_number_of_many_values_is_cut_at_a_decile_of_all_units():
    visits = np.repeat(np.arange(1, 41), 20)  # 10 units an arm at each value, 800 in all
    deciles = np.unique(np.quantile(visits, np.arange(1, 10) / 10, method="lower"))
    assert deciles.tolist() == [4, 8, 12, 16, 20, 24, 28, 32, 36]

    def yes(value, arm):  # a: 8 of 10 say yes below 12 and from 29, 2 between; b the reverse
        return 8 if (arm == "a") == (value < 12 or value >= 29) else 2

    w = bandit_weights(by_visits(range(1, 41), yes, n=10), **SAID, vary_by=["visits"])

    assert [one.segment for one in w.segments] == ["visits<12", "12<=visits<28", "visits>=28"]
    assert [one.units for one in w.segments] == [220, 320, 260]


def visited(cells):
    """A table from (visits, n, cost_a, cost_b) cells: n units an arm; half of each arm's costs
    are 3 under its average and half 3 over. `visits` may be None (missing)."""
    rows = {"id": [], "visits": [], "arm": [], "cost": []}
    for visits, n, cost_a, cost_b in cells:
        for arm, average in (("a", cost_a), ("b", cost_b)):
            first = len(rows["id"])
            rows["id"] += range(first, first + n)
            rows["visits"] += [visits] * n
            rows["arm"] += [arm] * n
            rows["cost"] += alternating(average - 3, average + 3, n)
    return pl.DataFrame(rows)


VISITED = [
    (2.0, 30, 9, 11),
    (4.0, 30, 9, 11),
    (6.0, 40, 11, 9),
    (7.0, 40, 11, 9),
    (8.0, 40, 11, 9),
    (9.0, 16, 9, 11),
    (12.0, 16, 9, 11),
    (None, 20, 9, 11),
    (float("inf"), 20, 9, 11),
]


def test_a_number_cut_twice_leaves_out_the_missing_and_the_infinite():
    w = bandit_weights(visited(VISITED), **COST, vary_by=["visits"])

    assert [one.segment for one in w.segments] == ["visits<6", "6<=visits<9", "visits>=9"]
    assert [one.units for one in w.segments] == [120, 240, 64]
    assert w.segments[1].when == {"visits": {"at_least": 6.0, "below": 9.0}}
    assert w.units == 504
    assert [leader(one) for one in w.segments] == ["a", "b", "a"]
    for value in (None, float("nan"), float("inf")):
        assert w.for_unit({"visits": value}) is w
    assert w.for_unit({"visits": 6}).segment == "6<=visits<9"
    assert w.for_unit({"visits": 9}).segment == "visits>=9"


def flagged(cells):
    """A table from (paid, arm, n, yes) cells, `paid` a truth value."""
    rows = {"id": [], "paid": [], "arm": [], "y": []}
    for paid, arm, n, yes in cells:
        first = len(rows["id"])
        rows["id"] += range(first, first + n)
        rows["paid"] += [paid] * n
        rows["arm"] += [arm] * n
        rows["y"] += cell(n, yes)
    return pl.DataFrame(rows)


def test_a_truth_column_is_met_by_a_truth_value(library):
    table = flagged(
        [
            (False, "a", 1900, 380),
            (False, "b", 1900, 570),
            (True, "a", 100, 60),
            (True, "b", 100, 20),
        ]
    )
    assert table["paid"].mean() == pytest.approx(0.05)

    w = bandit_weights(library(table), **SAID, vary_by=["paid"])

    assert len(w.segments) == 2
    assert w.for_unit({"paid": True}).segment != w.for_unit({"paid": False}).segment


def test_a_truth_column_of_objects_beside_a_missing_value_is_met_by_truth_values():
    table = flagged(
        [
            (False, "a", 1900, 380),
            (False, "b", 1900, 570),
            (True, "a", 100, 60),
            (True, "b", 100, 20),
        ]
    ).to_pandas()
    held = table["paid"].astype(object).tolist()
    held[0] = None
    table["paid"] = pd.Series(held, dtype=object)

    w = bandit_weights(table, **SAID, vary_by=["paid"])

    assert len(w.segments) == 2
    true, false = w.for_unit({"paid": True}), w.for_unit({"paid": False})
    assert true.segment != false.segment
    assert true.units == 200
    assert leader(true) == "a"
    assert leader(false) == "b"


TRUTHS = [
    (False, "a", 1900, 380),
    (False, "b", 1900, 570),
    (True, "a", 100, 60),
    (True, "b", 100, 20),
    (None, "a", 1, 0),
]


def assert_truth_groups(w):
    assert [one.segment for one in w.segments] == ["paid=false", "paid=true"]
    true, false = w.for_unit({"paid": True}), w.for_unit({"paid": False})
    assert (true.segment, true.units) == ("paid=true", 200)
    assert (false.segment, false.units) == ("paid=false", 3800)
    assert leader(true) == "a"
    assert leader(false) == "b"
    assert w.for_unit({"paid": 1}) is w


def test_a_truth_column_is_split_into_its_false_and_true_groups(library):
    w = bandit_weights(library(flagged(TRUTHS)), **SAID, vary_by=["paid"])

    assert_truth_groups(w)


def test_a_nullable_boolean_column_of_pandas_is_split_into_its_false_and_true_groups():
    table = flagged(TRUTHS).to_pandas()
    table["paid"] = table["paid"].astype("boolean")

    assert_truth_groups(bandit_weights(table, **SAID, vary_by=["paid"]))


def test_a_column_of_zeros_and_ones_is_still_split_by_a_number():
    table = flagged(TRUTHS).with_columns(pl.col("paid").cast(pl.Int64))

    w = bandit_weights(table, **SAID, vary_by=["paid"])

    assert [one.segment for one in w.segments] == ["paid<1", "paid>=1"]


def test_groups_stop_at_the_most(monkeypatch):
    # Of 200 units per cell: free is led strongly by a, team weakly by a, pro by b.
    # Three groups split team from pro. Capped at two, they stay together: free is led by a,
    # and team with pro together by b (210 to 190 of 400), so only free splits off.
    table = frame(
        [
            ("free", "a", 200, 190),
            ("free", "b", 200, 10),
            ("team", "a", 200, 110),
            ("team", "b", 200, 90),
            ("pro", "a", 200, 80),
            ("pro", "b", 200, 120),
        ]
    )

    assert len(bandit_weights(table, **SAID, vary_by=["plan"]).segments) == 3

    monkeypatch.setattr("increment.assignment.groups.MOST_GROUPS", 2)

    assert len(bandit_weights(table, **SAID, vary_by=["plan"]).segments) == 2


def test_units_without_a_value_count_for_everybody_and_for_no_group():
    cells = [("free", "a", 200, 40), ("free", "b", 200, 120)]
    cells += [("pro", "a", 200, 120), ("pro", "b", 200, 40)]
    table = frame([*cells, (None, "a", 50, 25), (None, "b", 50, 25)])
    without = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])

    w = bandit_weights(table, **SAID, vary_by=["plan"])

    assert [(one.segment, one.units, one.arms) for one in w.segments] == [
        (one.segment, one.units, one.arms) for one in without.segments
    ]
    assert w.units == 900
    assert [(note.code, note.details) for note in w.notes] == [
        ("missing_property", {"property": "plan", "units": 100})
    ]
    assert without.notes == ()
    assert "{" not in incr.explain("missing_property")  # a sentence, with no blanks to fill


def test_each_property_that_some_unit_lacks_has_a_note():
    missing = [None, float("nan"), float("inf")]
    visits = missing + [1.0] * (TABLE.height - 3)
    table = TABLE.with_columns(visits=pl.Series(visits, strict=False))

    w = bandit_weights(table, **SAID, vary_by=["visits", "plan"])

    assert w.segments == ()  # said also where no group is found
    assert [note.details for note in w.notes] == [{"property": "visits", "units": 3}]
    assert "3 units" in w.notes[0].message


@pytest.mark.parametrize(
    ("vary_by", "code"),
    [
        ("plan", "invalid_option"),
        ([], "invalid_option"),
        (["plan", "plan"], "invalid_option"),
        (["plan", 3], "invalid_option"),
        (["region"], "unknown_column"),
        (["arm"], "conflicting_option"),
        (["id"], "conflicting_option"),
        (["y"], "conflicting_option"),
        (["clean"], "conflicting_option"),
    ],
)
def test_what_vary_by_cannot_be_is_refused(vary_by, code):
    table = TABLE.with_columns(clean=pl.col("y"))
    said = SAID | {
        "metrics": [incr.conversion("y"), incr.conversion("clean")],
        "require": {"clean": {"at_least": 0.1}},
    }

    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(table, **said, vary_by=vary_by)
    assert (caught.value.code, caught.value.field) == (code, "vary_by")
    assert caught.value.route
    if code == "unknown_column":
        assert set(caught.value.allowed) == set(table.columns)


def test_groups_that_differ_have_different_revisions():
    swapped = frame(
        [("free", "a", 200, 120), ("free", "b", 200, 40)]
        + [("pro", "a", 200, 40), ("pro", "b", 200, 120)]
    )
    first = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])
    second = bandit_weights(swapped, **SAID, vary_by=["plan"])

    assert first.arms == second.arms
    assert first.revision != second.revision


def shares(one):
    """Each arm's share of the traffic, from its basis points."""
    return {arm["key"]: arm["weight_bps"] / 10_000 for arm in one.arms}


def shares_from(a_yes, b_yes, n):
    """The shares that two arms with `a_yes` and `b_yes` of `n` results each give."""
    results = {"a": {"y": rate(n, a_yes)}, "b": {"y": rate(n, b_yes)}}
    return shares(bandit_weights(results, maximize="y"))


def test_without_units_the_table_has_everybody_then_each_group():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])

    table = w.to_frame()

    assert table.columns == ["segment", "units", "a", "b"]
    assert table["segment"].to_list() == ["", "plan=free", "plan=pro"]
    assert table["units"].to_list() == [800, 400, 400]
    assert [{key: row[key] for key in ("a", "b")} for row in table.to_dicts()] == [
        shares_from(160, 160, 400),
        shares_from(40, 120, 200),
        shares_from(120, 40, 200),
    ]


def test_with_units_each_unit_has_the_weights_of_its_group():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])
    units = pl.DataFrame({"id": [7, 8, 9], "plan": ["pro", "free", None]})

    table = w.to_frame(units)

    assert table.columns == ["id", "plan", "segment", "a", "b"]
    assert table["id"].to_list() == [7, 8, 9]
    assert table["plan"].to_list() == ["pro", "free", None]
    assert table["segment"].to_list() == ["plan=pro", "plan=free", ""]
    assert [{key: row[key] for key in ("a", "b")} for row in table.to_dicts()] == [
        shares_from(120, 40, 200),
        shares_from(40, 120, 200),
        shares_from(160, 160, 400),
    ]


def test_every_column_of_units_is_kept_in_its_order():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])
    units = pl.DataFrame(
        {
            "name": ["Ada", "Bo"],
            "id": [7, 8],
            "plan": ["pro", "free"],
            "visits": [3, 4],
            "note": ["first", "second"],
        }
    )

    table = w.to_frame(units)

    assert table.columns == ["name", "id", "plan", "visits", "note", "segment", "a", "b"]
    assert table["name"].to_list() == ["Ada", "Bo"]
    assert table["note"].to_list() == ["first", "second"]
    assert table["segment"].to_list() == ["plan=pro", "plan=free"]


@pytest.mark.parametrize("taken", ["b", "segment"])
def test_a_column_of_units_named_as_an_arm_or_segment_is_refused(taken):
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])
    units = pl.DataFrame({"id": [7], "plan": ["pro"], taken: [1]})

    with pytest.raises(incr.IncrementError) as caught:
        w.to_frame(units)
    assert (caught.value.code, caught.value.field) == ("conflicting_option", "units")
    assert caught.value.route


def test_expected_values_are_the_centre_of_each_arm_in_its_group():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])

    rows = w.to_frame(values="expected").to_dicts()

    assert rows[0]["a"] == pytest.approx(160.5 / 401)  # everybody: a 160 of 400
    assert rows[1]["a"] == pytest.approx(40.5 / 201)  # plan=free: a 40 of 200
    assert rows[2]["b"] == pytest.approx(40.5 / 201)  # plan=pro: b 40 of 200


def test_a_result_from_a_mapping_has_one_row_for_everybody():
    w = bandit_weights({"a": {"y": rate(200, 40)}, "b": {"y": rate(200, 120)}}, maximize="y")

    assert w.to_frame().to_dicts() == [{"segment": "", "units": None, **shares(w)}]
    visitors = pl.DataFrame({"visitor": [1, 2]})
    assert w.to_frame(visitors).to_dicts() == [
        {"visitor": 1, "segment": "", **shares(w)},
        {"visitor": 2, "segment": "", **shares(w)},
    ]


def test_a_unit_at_a_cut_is_in_the_group_that_for_unit_gives_it():
    w = bandit_weights(by_visits(range(1, 11), flips_at(6)), **SAID, vary_by=["visits"])
    units = pl.DataFrame({"id": [1, 2, 3], "visits": [5.0, 6.0, None]})

    segments = w.to_frame(units)["segment"].to_list()

    assert len(w.segments) == 2
    assert segments == [
        w.for_unit({"visits": 5.0}).segment or "",
        w.for_unit({"visits": 6.0}).segment,
        "",
    ]
    assert segments[0] != segments[1]


def test_to_frame_refuses_a_values_it_does_not_give():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])

    with pytest.raises(incr.IncrementError) as caught:
        w.to_frame(values="share")
    assert (caught.value.code, caught.value.field) == ("invalid_option", "values")
    assert tuple(caught.value.allowed) == ("weights", "expected")
    assert caught.value.route


def test_to_frame_refuses_units_without_a_column_of_vary_by():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])

    with pytest.raises(incr.IncrementError) as caught:
        w.to_frame(pl.DataFrame({"id": [7]}))
    assert (caught.value.code, caught.value.field) == ("unknown_column", "units")
    assert caught.value.route


def test_an_arm_named_like_a_column_of_the_table_is_refused():
    named = frame(
        [("free", "segment", 200, 40), ("free", "b", 200, 120)]
        + [("pro", "segment", 200, 120), ("pro", "b", 200, 40)]
    )
    w = bandit_weights(named, **SAID, vary_by=["plan"])

    with pytest.raises(incr.IncrementError) as caught:
        w.to_frame()
    assert (caught.value.code, caught.value.field) == ("conflicting_option", "arms")
    assert caught.value.route


@pytest.mark.parametrize("arm", ["segment", "plan"])
def test_an_arm_named_like_a_column_of_units_is_refused(arm):
    named = frame(
        [("free", arm, 200, 40), ("free", "b", 200, 120)]
        + [("pro", arm, 200, 120), ("pro", "b", 200, 40)]
    )
    w = bandit_weights(named, **SAID, vary_by=["plan"])
    units = pl.DataFrame({"id": [7], "plan": ["pro"]})

    with pytest.raises(incr.IncrementError) as caught:
        w.to_frame(units)
    assert (caught.value.code, caught.value.field) == ("conflicting_option", "arms")
    assert caught.value.route


def test_missing_cells_in_pandas_units_stay_missing():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])
    units = pd.DataFrame(
        {
            "id": pd.array([7, None], dtype="Int64"),
            "plan": pd.array(["pro", None], dtype="string"),
        }
    )

    table = w.to_frame(units)

    assert table["segment"].tolist() == ["plan=pro", ""]
    assert table["id"].tolist()[0] == 7
    assert pd.isna(table["id"].tolist()[1])
    assert pd.isna(table["plan"].tolist()[1])
    assert table["a"].tolist()[1] == shares_from(160, 160, 400)["a"]


def test_converting_units_to_pandas_keeps_missing_cells_missing():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])
    units = pl.DataFrame({"id": [7, None], "plan": ["pro", None]})

    table = w.to_frame(units, backend="pandas")

    assert isinstance(table, pd.DataFrame)
    assert table["segment"].tolist() == ["plan=pro", ""]
    assert table["id"].tolist()[0] == 7
    assert pd.isna(table["id"].tolist()[1])
    assert pd.isna(table["plan"].tolist()[1])
    assert table["a"].tolist()[1] == shares_from(160, 160, 400)["a"]


def test_converting_pandas_units_to_polars_needs_no_pyarrow(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])
    units = pd.DataFrame(
        {
            "id": pd.array([7, None], dtype="Int64"),
            "plan": pd.Series(["pro", None], dtype=object),  # pandas' own text needs pyarrow
        }
    )

    table = w.to_frame(units, backend="polars")

    assert isinstance(table, pl.DataFrame)
    assert table["segment"].to_list() == ["plan=pro", ""]
    assert table["id"].to_list() == [7, None]
    assert table["plan"].to_list() == ["pro", None]


def test_arms_keep_their_float_type_when_converted_from_an_empty_table():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])
    units = pd.DataFrame({"id": pd.array([], dtype="Int64"), "plan": pd.array([], dtype="string")})

    table = w.to_frame(units, backend="polars")

    assert table["a"].dtype == pl.Float64
    assert table["b"].dtype == pl.Float64
    assert table["segment"].dtype == pl.String


def test_converting_a_units_table_with_an_index_keeps_only_its_columns():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])
    units = pd.DataFrame({"id": [7, 8], "plan": ["pro", "free"]}, index=[5, 9])

    table = w.to_frame(units, backend="pyarrow")

    assert table.column_names == ["id", "plan", "segment", "a", "b"]


def test_the_table_is_in_the_library_of_units_unless_backend_names_another():
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])
    units = pl.DataFrame({"id": [7], "plan": ["pro"]})

    assert isinstance(w.to_frame(units.to_pandas()), pd.DataFrame)
    assert isinstance(w.to_frame(units.to_pandas(), backend="polars"), pl.DataFrame)
    assert isinstance(w.to_frame(), pl.DataFrame)
