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
from scipy.stats import chi2, norm

import increment as incr
from increment.assignment import bandit_weights
from increment.assignment.conditions import meets

ABSENT = object()

PRO = ["pro"]
NUMBER = {"arm": "arm", "unit": "id", "metrics": [incr.mean("c")], "maximize": "c"}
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


def cell(n, yes):
    """n units of which `yes` say yes: the ones first, then zeros."""
    return [1] * yes + [0] * (n - yes)


def rate(n, successes):
    return {"n": n, "successes": successes}


def dealt(cells, *properties, goal):
    """A table from (each property's value, arm, results) cells: one unit for each result."""
    rows = [(*held, arm, one) for *held, arm, results in cells for one in results]
    names = [*properties, "arm", goal]
    return pl.DataFrame(rows, names, orient="row", infer_schema_length=None).with_row_index("id")


def frame(cells, *properties, labels=None):
    """A table from (each property's value, arm, n, yes) cells; the property is the plan unless named.
    With `labels`, a text column `noise` is dealt in turn."""
    results = [(*held, cell(n, yes)) for *held, n, yes in cells]
    table = dealt(results, *(properties or ("plan",)), goal="y")
    if not labels:
        return table
    parts = [part for *_, n, yes in cells for part in (yes, n - yes)]
    return table.with_columns(
        noise=pl.Series([f"label {i % labels}" for n in parts for i in range(n)])
    )


# Arm a converts 600 of 4,000 and arm b 1,200 of 4,000, whatever the plan.
TABLE = frame(
    [("free", "a", 2000, 200), ("free", "b", 2000, 400)]
    + [("pro", "a", 2000, 400), ("pro", "b", 2000, 800)]
)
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


def test_vary_by_beside_sums_or_a_summary_is_refused():
    sums = {"a": {"y": rate(4000, 600)}, "b": {"y": rate(4000, 1200)}}
    summary = incr.summarize(TABLE, arm="arm", unit="id", metrics=[incr.conversion("y")])

    for arms in (sums, summary):
        with pytest.raises(incr.IncrementError) as caught:
            bandit_weights(arms, maximize="y", vary_by=["plan"])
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
    cells = [(low, "a", 200, 100), (low, "b", 200, 20), (high, "a", 200, 20), (high, "b", 200, 100)]
    return frame(cells, "price").with_columns(pl.col("price").cast(pl.Decimal(38, scale)))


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


def barred(cells):
    """A table from (plan, arm, costs, clean) cells: a unit for each cost, `clean` of them clean."""
    table = dealt([one[:3] for one in cells], "plan", goal="cost")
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

    short = bandit_weights(dealt(cells(29), "plan", goal="cost"), **COST, vary_by=["plan"])
    assert short.segments == ()
    full = bandit_weights(dealt(cells(30), "plan", goal="cost"), **COST, vary_by=["plan"])
    assert [one.segment for one in full.segments] == ["plan=free", "plan=pro"]


def test_an_arm_with_no_spread_on_a_side_is_tested_at_the_floor():
    cells = [
        ("free", "a", [1.0] * 50),
        ("free", "b", [2.0] * 50),
        ("pro", "a", [2.0] * 50),
        ("pro", "b", [1.0] * 50),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w = bandit_weights(dealt(cells, "plan", goal="cost"), **COST, vary_by=["plan"])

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
        ("easy", "a", alternating(0.9, 1.1, 200), 190),
        ("easy", "b", alternating(8.9, 9.1, 200), 194),
        ("hard", "a", alternating(0.9, 1.1, hard), hard_a),
        ("hard", "b", alternating(8.9, 9.1, hard), hard_b),
    ]
    return barred(cells).rename({"plan": "kind"})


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


def test_a_table_with_no_units_yet_gives_the_call_without_vary_by():
    design = incr.Randomized(allocation={"a": 1, "b": 1})
    empty = TABLE.head(0)

    w = bandit_weights(empty, **SAID, vary_by=["plan"], design=design)

    assert w.segments == ()
    assert w == bandit_weights(empty, **SAID, design=design)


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
    """c has nine results on free, below OWN, so it does not lead free; b leads both sides.
    The plans hold 809 and 6000 of the 6809 units, 0.119 and 0.881. Weighted over them:
    c = 0.119·1.00 + 0.881·0.05 = 0.163; b = 0.119·0.20 + 0.881·0.40 = 0.376;
    a = 0.119·0.10 + 0.881·0.20 = 0.188. So b leads the whole, and the plans join.
    """
    cells = [
        ("free", "a", 400, 40),
        ("free", "b", 400, 80),
        ("free", "c", 9, 9),
        ("pro", "a", 2000, 400),
        ("pro", "b", 2000, 800),
        ("pro", "c", 2000, 100),
    ]
    free = {"a": {"y": rate(400, 40)}, "b": {"y": rate(400, 80)}, "c": {"y": rate(9, 9)}}
    chance = bandit_weights(free, maximize="y").chance_right_pick
    assert max(chance, key=chance.get) == "c"  # among all three, c would lead free

    w = bandit_weights(frame(cells), **SAID, vary_by=["plan"])
    assert w.segments == ()
    assert leader(w) == "b"


def test_an_arm_with_few_results_at_a_value_can_lead_everybody():
    """c has nine results on free and 300 of 2000 on pro. Spread over the plans as the units
    compared are, 4009 and 6000 of 10009 (0.4005 and 0.5995): c = 0.4005·1.00 + 0.5995·0.15 = 0.490,
    b = 0.4005·0.20 + 0.5995·0.40 = 0.320, a = 0.4005·0.10 + 0.5995·0.20 = 0.160. So c leads the
    whole. On free, c is not compared and b leads (0.20 against 0.10); on pro, b leads (0.40).
    The plans differ, so there are two groups.
    """
    cells = [
        ("free", "a", 2000, 200),
        ("free", "b", 2000, 400),
        ("free", "c", 9, 9),
        ("pro", "a", 2000, 400),
        ("pro", "b", 2000, 800),
        ("pro", "c", 2000, 300),
    ]
    w = bandit_weights(frame(cells), **SAID, vary_by=["plan"])

    assert [one.segment for one in w.segments] == ["plan=free", "plan=pro"]
    assert leader(w) == "c"
    assert leader(w.for_unit({"plan": "pro"})) == "b"


def test_two_sides_join_only_when_the_arm_leading_both_leads_them_together():
    """On plan a, B has 0.90 to A's 0.70; on b, 0.13 to 0.10. Pooled, A has 0.645 and B 0.20.
    Spread over the plans as the compared units are (half each), A has 0.5·0.70 + 0.5·0.10 = 0.40
    and B has 0.5·0.90 + 0.5·0.13 = 0.515: B leads both plans and the whole, so they join.
    """
    table = frame(
        [
            ("a", "A", 2000, 1400),
            ("a", "B", 200, 180),
            ("b", "A", 200, 20),
            ("b", "B", 2000, 260),
        ]
    )
    w = bandit_weights(table, **SAID, vary_by=["plan"])

    assert w.segments == ()
    assert shares(w)["B"] > shares(w)["A"]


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
    w = bandit_weights(frame(cells, "plan", "os"), **SAID, vary_by=["os", "plan"])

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
        return frame(
            [
                (1, "a", 2000, low[0]),
                (1, "b", 2000, low[1]),
                (2, "a", 2000, 200),
                (2, "b", 2000, 1800),
                (3, "a", 2000, high[0]),
                (3, "b", 2000, high[1]),
            ],
            "visits",
        )

    p = bandit_weights(visits((1900, 100), (1400, 600)), **SAID, vary_by=["visits"])
    q = bandit_weights(visits((1400, 600), (1900, 100)), **SAID, vary_by=["visits"])

    assert [(one.segment, one.when) for one in p.segments] == [
        (one.segment, one.when) for one in q.segments
    ]
    assert p.revision == q.revision


def test_two_splits_at_zero_chance_do_not_depend_on_the_order_of_vary_by():
    """os flips the leader and plan only changes the gap: both splits' chances underflow to 0."""
    cells = []
    for plan, gap in (("free", 0.2), ("pro", 1.5)):
        for os_, flip in (("app", 2.0), ("web", -2.0)):
            for arm, sign in (("a", -1), ("b", 1)):
                centre = 10 + sign * (gap + flip) / 2  # b costs gap + flip more than a
                cells.append((plan, os_, arm, alternating(centre - 0.1, centre + 0.1, 2000)))
    table = dealt(cells, "plan", "os", goal="cost")

    for order in (["os", "plan"], ["plan", "os"]):
        w = bandit_weights(table, **COST, vary_by=order)
        assert [one.segment for one in w.segments] == ["os=app", "os=web"]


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
    w = bandit_weights(frame(PLANNED, "plan", "visits"), **SAID, vary_by=["plan", "visits"])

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
    return frame([(one, arm, n, yes(one, arm)) for one in values for arm in "ab"], "visits")


def flips_at(cut):
    """Arm a says yes 20 times in 100 below the cut and 50 from it; arm b the other way round."""
    return lambda value, arm: (
        (20 if arm == "a" else 50) if value < cut else (50 if arm == "a" else 20)
    )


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


def test_a_number_of_ten_values_is_cut_at_each_value():
    # Deciles of ten equal groups never cut at the tenth value; here a leads below 10, b at 10.
    def yes(value, arm):  # 80 of 100 say yes for the leader, 20 for the other arm
        return 80 if (arm == "a") == (value < 10) else 20

    w = bandit_weights(by_visits(range(1, 11), yes), **SAID, vary_by=["visits"])

    assert [one.segment for one in w.segments] == ["visits<10", "visits>=10"]
    assert [one.units for one in w.segments] == [1800, 200]


def visited(cells):
    """A table from (visits, n, cost_a, cost_b) cells: n units an arm; half of each arm's costs
    are 3 under its average and half 3 over. `visits` may be None (missing)."""
    costs = [
        (visits, arm, alternating(average - 3, average + 3, n))
        for visits, n, *averages in cells
        for arm, average in zip("ab", averages, strict=True)
    ]
    return dealt(costs, "visits", goal="cost")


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


def test_a_truth_column_is_met_by_a_truth_value(library):
    table = frame(
        [
            (False, "a", 1900, 380),
            (False, "b", 1900, 570),
            (True, "a", 100, 60),
            (True, "b", 100, 20),
        ],
        "paid",
    )
    assert table["paid"].mean() == pytest.approx(0.05)

    w = bandit_weights(library(table), **SAID, vary_by=["paid"])

    assert len(w.segments) == 2
    assert w.for_unit({"paid": True}).segment != w.for_unit({"paid": False}).segment


def test_a_truth_column_of_objects_beside_a_missing_value_is_met_by_truth_values():
    table = frame(
        [
            (False, "a", 1900, 380),
            (False, "b", 1900, 570),
            (True, "a", 100, 60),
            (True, "b", 100, 20),
        ],
        "paid",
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
    w = bandit_weights(library(frame(TRUTHS, "paid")), **SAID, vary_by=["paid"])

    assert_truth_groups(w)


def test_a_nullable_boolean_column_of_pandas_is_split_into_its_false_and_true_groups():
    table = frame(TRUTHS, "paid").to_pandas()
    table["paid"] = table["paid"].astype("boolean")

    assert_truth_groups(bandit_weights(table, **SAID, vary_by=["paid"]))


def test_a_column_of_zeros_and_ones_is_still_split_by_a_number():
    table = frame(TRUTHS, "paid").with_columns(pl.col("paid").cast(pl.Int64))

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


# Arms handed out by a property: each arm's results are weighed to how all units are spread over it.


def weighed_notes(w):
    return [
        (note.code, note.details) for note in w.notes if note.code == "compared_within_property"
    ]


def test_a_number_property_that_hands_out_the_arms_is_weighed_out():
    """Yes rates by visits: A 0.10 at 1 and 0.50 at 2; B 0.14 and 0.54. B is better at both.

    Units: at 1, A 100 and B 900; at 2, A 900 and B 100. Pooled, A has 460 of 1000 and B 180.
    Weighed to how all units are spread over visits (half at each value), A has
    (0.10 + 0.50) / 2 = 0.30 and B (0.14 + 0.54) / 2 = 0.34. There is no group: B leads at both.
    """
    table = frame(
        [(1, "A", 100, 10), (1, "B", 900, 126), (2, "A", 900, 450), (2, "B", 100, 54)], "visits"
    )

    plain = bandit_weights(table, **SAID)
    w = bandit_weights(table, **SAID, vary_by=["visits"])

    assert shares(plain)["A"] > shares(plain)["B"]
    assert shares(w)["B"] > shares(w)["A"]
    assert abs(w.expected["A"] - 0.30) <= 0.02
    assert abs(w.expected["B"] - 0.34) <= 0.02
    assert w.segments == ()
    assert weighed_notes(w) == [("compared_within_property", {"properties": ["visits"], "raw": []})]


def test_a_third_arm_with_few_units_does_not_switch_off_a_property_that_hands_out_the_arms():
    """The table of the test above, with arm C of 8 units, four at each value, none of them yes.
    Each bin expects only 4 units of C, under the 5 the flag's test asks for, so both bins would
    leave the test unless the rarest arm leaves it first. Then the property is found and A and B
    are weighed to the spread of units over visits: B leads A, as it does at each value.
    """
    table = frame(
        [
            (1, "A", 100, 10),
            (1, "B", 900, 126),
            (1, "C", 4, 0),
            (2, "A", 900, 450),
            (2, "B", 100, 54),
            (2, "C", 4, 0),
        ],
        "visits",
    )
    w = bandit_weights(table, **SAID, vary_by=["visits"])

    assert weighed_notes(w) == [
        ("compared_within_property", {"properties": ["visits"], "raw": ["C"]})
    ]
    assert shares(w)["B"] > shares(w)["A"]


def test_an_arm_that_enters_late_does_not_cut_the_others_down_to_its_week():
    """Ten weeks; A has 300 units a week with 90 yes, B 300 with 78 yes, the same every week.
    D has 200 units in the last week only, 50 yes. Each arm's rate is the same in every week, so
    the weights only spread A and B over the set's weeks, and the set includes D's 200 units:
    week 9 is 800 of 6200 units, the others 600 each. A's weights are 10 * 600 / 6200 = 0.968 in
    weeks 0 to 8 and 10 * 800 / 6200 = 1.290 in week 9, so its effective count is
    3000**2 / 3028.15 = 2972 of 3000. That moves its share by a bps or two at most; D keeps its
    raw results. Before, D had no unit in the nine earlier weeks, so those weeks left for every
    arm, and A and B were compared on the last week alone, which moved their shares by hundreds.
    """
    table = frame(
        [(f"w{k}", "A", 300, 90) for k in range(10)]
        + [(f"w{k}", "B", 300, 78) for k in range(10)]
        + [("w9", "D", 200, 50)],
        "week",
    )

    plain = bandit_weights(table, **SAID)
    w = bandit_weights(table, **SAID, vary_by=["week"])

    assert weighed_notes(w) == [
        ("compared_within_property", {"properties": ["week"], "raw": ["D"]})
    ]
    assert w.segments == ()
    weighed = {arm["key"]: arm["weight_bps"] for arm in w.arms}
    raw = {arm["key"]: arm["weight_bps"] for arm in plain.arms}
    assert weighed["D"] == raw["D"]
    assert abs(weighed["A"] - raw["A"]) <= 2
    assert abs(weighed["B"] - raw["B"]) <= 2


def test_two_arms_that_share_only_some_weeks_are_both_weighed_over_those_weeks():
    """Ten weeks; A has 300 units a week, 90 yes in weeks 0 to 7 and 150 yes in weeks 8 and 9.
    D has 300 units in weeks 8 and 9 only, 120 yes in each. With two arms, nothing leaves:
    weeks 0 to 7 hold no D unit, so they drop out for both arms, and A and D are weighed over
    weeks 8 and 9 alone. A's rate there is 150 / 300 = 0.50 in each week, D's is 120 / 300 = 0.40,
    and the weights only spread each arm over those two equal weeks, so A reads 0.50 and D 0.40.
    If the rule let D leave (its own weeks are the fewest), A would be weighed over all ten weeks
    against the set's week totals, 300 units in weeks 0 to 7 and 600 in weeks 8 and 9:
    (8 * 300 * 0.30 + 2 * 600 * 0.50) / (8 * 300 + 2 * 600) = 1,320 / 3,600 = 0.37, not 0.50.
    """
    table = frame(
        [(f"w{k}", "A", 300, 90 if k < 8 else 150) for k in range(10)]
        + [(f"w{k}", "D", 300, 120) for k in (8, 9)],
        "week",
    )
    w = bandit_weights(table, **SAID, vary_by=["week"])

    assert weighed_notes(w) == [("compared_within_property", {"properties": ["week"], "raw": []})]
    assert abs(w.expected["A"] - 0.50) <= 0.01
    assert abs(w.expected["D"] - 0.40) <= 0.01
    assert shares(w)["A"] > shares(w)["D"]


def test_a_third_arm_in_seven_weeks_is_kept_while_those_weeks_hold_most_of_the_units():
    """Ten weeks; A and B have 100 units a week in every week. C has 40 units a week in weeks 0
    to 6 only, 12 yes in each week. A has 20 yes a week in weeks 0 to 6 and 60 yes a week in weeks
    7 to 9, so A's rate is 0.20 in the kept weeks; B has 50 yes a week. The weeks with all three
    arms hold 7 * 240 = 1,680 of the set's 2,280 units, 0.74, which is over half, so no arm leaves.
    The three weeks without C drop out for every arm, and A is weighed over weeks 0 to 6, where
    each week holds the same 240 units and A's 100 units carry equal weight: A reads 0.20.
    If the threshold were 0.9, C would leave, and A would be weighed over all ten weeks against
    the set's week totals, 240 in weeks 0 to 6 and 200 in weeks 7 to 9:
    (7 * 240 * 0.20 + 3 * 200 * 0.60) / (7 * 240 + 3 * 200) = 696 / 2,280 = 0.305, not 0.20.
    """
    table = frame(
        [(f"w{k}", "A", 100, 20 if k < 7 else 60) for k in range(10)]
        + [(f"w{k}", "B", 100, 50) for k in range(10)]
        + [(f"w{k}", "C", 40, 12) for k in range(7)],
        "week",
    )
    w = bandit_weights(table, **SAID, vary_by=["week"])

    assert weighed_notes(w) == [("compared_within_property", {"properties": ["week"], "raw": []})]
    assert abs(w.expected["A"] - 0.20) <= 0.01


def test_a_plan_gap_in_the_weeks_of_the_arm_with_fewest_results_is_not_a_segment():
    """Ten weeks, two plans, free and pro, with the same units on each plan. A has 10 units a week
    and 3 yes a week (0.30) in every week. B has 400 units and 200 yes a week (0.50) in every week.
    D has 60 units a week in weeks 8 and 9 only: 6 yes a week on free (0.10), 42 on pro (0.70).
    Each plan holds 100 + 4,000 + 120 = 4,220 units, and weeks 8 and 9 hold 940 of them, 22 per
    cent, under half, so the rule looks at the arms' own weeks. A has 100 units a plan and D 120,
    so A has the fewest results. D's gap between plans is real, but it is in two weeks only.
    Cochran's Q for D across the plans is (0.10 - 0.70)**2 / (0.10 * 0.90 / 120 + 0.70 * 0.30 / 120)
    = 0.36 / 0.0025 = 144, on one degree of freedom, so chance is far below 0.01 however many
    splits are tried. The rule must keep it out: D leaves, A and B are weighed over all ten weeks,
    and each shows one rate on both plans (A 0.30, B 0.50), so there is no segment.
    If no arm left, D's plan gap over weeks 8 and 9 would be found. If A, the arm with fewest
    results, left, B and D would be compared, and D's gap would be found.
    """
    cells = []
    for plan in ("free", "pro"):
        for k in range(10):
            cells.append((plan, f"w{k}", "A", 10, 3))
            cells.append((plan, f"w{k}", "B", 400, 200))
        for k in (8, 9):
            cells.append((plan, f"w{k}", "D", 60, 6 if plan == "free" else 42))
    table = frame(cells, "plan", "week")

    w = bandit_weights(table, **SAID, vary_by=["plan", "week"])

    assert w.segments == ()
    assert abs(w.expected["A"] - 0.30) <= 0.01
    assert abs(w.expected["B"] - 0.50) <= 0.01


def test_a_text_property_that_hands_out_the_arms_is_weighed_out():
    """Yes rates by plan: A 0.10 free, 0.50 pro, 0.90 team; B 0.20, 0.60, 0.95. B is better in each.

    Units: A 100, 300, 600; B 600, 300, 100. Pooled, A has 700 yes of 1000 and B 395.
    All units are 700, 600 and 700 over the plans: shares 0.35, 0.30 and 0.35. Weighed to them,
    A has 0.035 + 0.150 + 0.315 = 0.500 and B 0.070 + 0.180 + 0.3325 = 0.5825. No group: B leads each plan.
    """
    table = frame(
        [
            ("free", "A", 100, 10),
            ("pro", "A", 300, 150),
            ("team", "A", 600, 540),
            ("free", "B", 600, 120),
            ("pro", "B", 300, 180),
            ("team", "B", 100, 95),
        ]
    )

    plain = bandit_weights(table, **SAID)
    w = bandit_weights(table, **SAID, vary_by=["plan"])

    assert shares(plain)["A"] > shares(plain)["B"]
    assert shares(w)["B"] > shares(w)["A"]
    assert abs(w.expected["A"] - 0.500) <= 0.02
    assert abs(w.expected["B"] - 0.5825) <= 0.02
    assert w.segments == ()
    assert weighed_notes(w) == [("compared_within_property", {"properties": ["plan"], "raw": []})]


def number_table(level):
    """Plan by arm, 400 to 700 units a cell, each value the level, the cell's shift, and one more
    or less in turn: a spread of exactly 1 in every cell. Pro: A 300 units at shift 1.0, B 100 at
    0.5; free: A 100 at 0.5, B 300 at 1.5. The plan hands out the arms, so it is flagged.
    """
    shifts = {("pro", "A"): 1.0, ("pro", "B"): 0.5, ("free", "A"): 0.5, ("free", "B"): 1.5}
    sizes = {("pro", "A"): 300, ("pro", "B"): 100, ("free", "A"): 100, ("free", "B"): 300}
    cells = [
        (
            plan,
            arm,
            [level + shifts[plan, arm] + (1.0 if k % 2 == 0 else -1.0) for k in range(size)],
        )
        for (plan, arm), size in sizes.items()
    ]
    return dealt(cells, "plan", goal="c")


def test_a_number_with_a_large_level_gives_the_chances_it_gives_at_a_small_level():
    """The same table as `number_table` at level 0 and at level 1e8.

    Adding 1e8 to every value moves each arm's mean by 1e8 and leaves its spread at 1, so the
    chance that each arm is the best, and the chance in each group, must be the same to 1e-6;
    each expected value must move by 1e8 to a relative 1e-12. Squares of values near 1e8 carry
    an error of about 1 per unit, larger than the spread's sums, which is why the weights must
    be made from values centred on the set's mean.
    """
    small = bandit_weights(number_table(0.0), **NUMBER, vary_by=["plan"])
    large = bandit_weights(number_table(1e8), **NUMBER, vary_by=["plan"])

    for arm in ("A", "B"):
        assert abs(large.chance_right_pick[arm] - small.chance_right_pick[arm]) <= 1e-6
        assert abs(large.expected[arm] - small.expected[arm] - 1e8) <= 1e8 * 1e-12
    assert len(large.segments) == len(small.segments)
    for big, little in zip(large.segments, small.segments, strict=True):
        for arm in ("A", "B"):
            assert abs(big.chance_right_pick[arm] - little.chance_right_pick[arm]) <= 1e-6


def test_a_bar_on_a_number_goal_is_weighed_too():
    """Clean by kind: cheap 0.95 on easy and 0.60 on hard; dear 0.97 on both. Costs 0.25 and 9.

    Units: easy, cheap 900 and dear 100; hard, cheap 100 and dear 900. Pooled, cheap is clean
    915 of 1000, passes the bar of 0.90, and is cheaper: cheap gets the larger weight. Over all
    units, cheap is clean 0.5 * 0.95 + 0.5 * 0.60 = 0.775, fails the bar: dear gets the larger
    weight. Groups: on easy cheap leads; on hard cheap fails the bar and dear leads.
    """
    cells = [
        ("easy", "cheap", alternating(0.2, 0.3, 900), 855),
        ("easy", "dear", alternating(8.5, 9.5, 100), 97),
        ("hard", "cheap", alternating(0.2, 0.3, 100), 60),
        ("hard", "dear", alternating(8.5, 9.5, 900), 873),
    ]
    table = barred(cells).rename({"plan": "kind"})

    plain = bandit_weights(table, **BAR)
    w = bandit_weights(table, **BAR, vary_by=["kind"])

    assert shares(plain)["cheap"] > shares(plain)["dear"]
    assert shares(w)["dear"] > shares(w)["cheap"]
    assert [one.segment for one in w.segments] == ["kind=easy", "kind=hard"]
    assert leader(w.for_unit({"kind": "easy"})) == "cheap"
    assert leader(w.for_unit({"kind": "hard"})) == "dear"


def two_rates(cells):
    """A table from (plan, arm, n, yes, bar_yes) cells: goal `y` of each unit and bar `z`."""
    table = dealt([(plan, arm, cell(n, yes)) for plan, arm, n, yes, _ in cells], "plan", goal="y")
    return table.with_columns(
        z=pl.Series([flag for *_, n, _, bar in cells for flag in cell(n, bar)])
    )


def test_a_yes_or_no_bar_is_read_from_its_own_metric():
    """Goal y, bar z at 0.50. On free, a has y 0.30 and z 0.90, b has 0.70 and 0.20; on pro the
    other way round for z: a 0.30 and 0.20, b 0.70 and 0.90. Units: a free 400, pro 100;
    b free 100, pro 400. On free only a passes the bar, on pro only b: a leads free, b leads pro.
    Read as the goal's y, the bar would pass b on both plans.
    """
    table = two_rates(
        [
            ("free", "a", 400, 120, 360),
            ("free", "b", 100, 70, 20),
            ("pro", "a", 100, 30, 20),
            ("pro", "b", 400, 280, 360),
        ]
    )
    said = SAID | {"metrics": [incr.conversion("y"), incr.conversion("z")]}

    w = bandit_weights(table, **said, require={"z": {"at_least": 0.5}}, vary_by=["plan"])

    assert [one.segment for one in w.segments] == ["plan=free", "plan=pro"]
    assert leader(w.for_unit({"plan": "free"})) == "a"
    assert leader(w.for_unit({"plan": "pro"})) == "b"


def test_the_arm_that_leaves_is_the_one_that_alone_keeps_the_fewest_units():
    """Ten weeks. A has 100 units and B 300 in every week; D has 2,000 units in the last week only.
    The last week holds 2,400 of 6,000 units, under half, so one arm leaves. Alone, A and B each
    keep all 6,000 units, while D keeps the last week's 2,000, so D leaves and A and B are weighed
    over the ten weeks. Their rates are the same in every week (A 0.20, B 0.30).
    """
    cells = (
        [(week, "A", 100, 20) for week in range(10)]
        + [(week, "B", 300, 90) for week in range(10)]
        + [(9, "D", 2000, 1000)]
    )
    table = frame(cells, "week")

    plain = bandit_weights(table, **SAID)
    w = bandit_weights(table, **SAID, vary_by=["week"])

    assert abs(w.expected["A"] - 0.20) <= 0.005
    assert abs(w.expected["B"] - 0.30) <= 0.005
    # A's count over the weeks is 500 when weighed, 1,000 raw: the exact value tells them apart.
    for arm in ("A", "B"):
        assert w.expected[arm] == pytest.approx(centre(*weighed_rate(cells, arm)), abs=1e-9)
    for arm, share in shares(plain).items():
        assert abs(shares(w)[arm] - share) <= 0.02


def test_an_arm_seen_in_few_weeks_does_not_limit_the_others_to_those_weeks():
    """Ten weeks. A has 20 units a week, 4 yes, in every week (0.20). B has 580 a week with 174 yes
    (0.30) in weeks 0 to 8, and 300 in week 9 with 72 yes (0.24). D and E have 300 units each in
    week 9 only, with 75 and 45 yes (0.25 and 0.15).

    While D and E are compared, only week 9 holds units of all four arms: 920 of 6,320 units, under
    half. D keeps 920 alone, as E does; they tie on results, so D leaves, then E keeps 920 alone
    and leaves. A and B are weighed over the ten weeks, the week shares taken over all 6,320 units
    of the set, D's and E's included. B's weighed rate is therefore pulled toward its week 9 share
    of the set, not its week 9 rate of 0.24 alone.
    """
    base = [(f"w{k}", "A", 20, 4) for k in range(10)] + [(f"w{k}", "B", 580, 174) for k in range(9)]
    cells = base + [("w9", "B", 300, 72), ("w9", "D", 300, 75), ("w9", "E", 300, 45)]
    table = frame(cells, "week")

    plain = bandit_weights(table, **SAID)
    w = bandit_weights(table, **SAID, vary_by=["week"])

    for arm in ("A", "B"):
        assert w.expected[arm] == pytest.approx(centre(*weighed_rate(cells, arm)), abs=1e-9)
    for arm in ("D", "E"):
        assert w.expected[arm] == pytest.approx(plain.expected[arm], abs=1e-9)
    assert weighed_notes(w) == [
        ("compared_within_property", {"properties": ["week"], "raw": ["D", "E"]})
    ]


# Per-unit closed forms: a unit weighs the units of all arms in its bin over its arm's units there,
# and the expected value is the weighed mean of the results.


def by_device(cells):
    """A table from (plan, device, arm, n, yes) cells."""
    results = [(plan, device, arm, cell(n, yes)) for plan, device, arm, n, yes in cells]
    return dealt(results, "plan", "device", goal="y")


def weighed_rate(cells, arm, target=None):
    """`arm`'s weighed yes rate and its effective count, from (bin, arm, n, yes) cells. Each unit
    weighs the units of all arms in its bin over the arm's units there; with `target`, the share
    each bin should hold."""
    totals = {}
    for key, _, n, _ in cells:
        totals[key] = totals.get(key, 0) + n
    num = den = sq = 0.0
    for key, one_arm, n, yes in cells:
        if one_arm != arm:
            continue
        w = (totals[key] if target is None else target[key]) / n
        for one in cell(n, yes):
            num += w * one
            den += w
            sq += w * w
    return num / den, den * den / sq


def centre(mean, count):
    """The expected value of a weighed rate: one imaginary result, worth half a success, in its
    effective count."""
    return (mean * count + 0.5) / (count + 1)


# On device m, B is better by 0.10 in both plans; on device w, A is. Pooled over the plans every
# arm has 0.45 on m and on w, so only the weighed test finds the devices.
SPLIT_BY_DEVICE = [
    ("pro", "m", "A", 500, 300),
    ("pro", "m", "B", 300, 210),
    ("free", "m", "A", 300, 60),
    ("free", "m", "B", 500, 150),
    ("pro", "w", "A", 150, 105),
    ("pro", "w", "B", 250, 150),
    ("free", "w", "A", 250, 75),
    ("free", "w", "B", 150, 30),
]


def test_a_split_only_the_weighed_test_finds_is_kept_and_its_groups_are_weighed():
    """Pooled, A and B each have 540 yes of 1200: 0.45. Within device m, plan pro has 800 units
    and free 800; A's plan rates are 0.6 and 0.2, so A weighs 0.5 * 0.6 + 0.5 * 0.2 = 0.40 on m and
    B 0.5 * 0.7 + 0.5 * 0.3 = 0.50. On w, plan pro and free hold 400 units each; A has 0.5 * 0.7 +
    0.5 * 0.3 = 0.50 and B 0.5 * 0.6 + 0.5 * 0.2 = 0.40. So B leads on m and A on w.
    """
    table = by_device(SPLIT_BY_DEVICE)
    plain = bandit_weights(table, **SAID)
    w = bandit_weights(table, **SAID, vary_by=["plan", "device"])

    assert plain.expected["A"] == pytest.approx((540 + 0.5) / 1201, abs=1e-9)
    assert plain.expected["B"] == pytest.approx((540 + 0.5) / 1201, abs=1e-9)
    segs = {one.segment: one for one in w.segments}
    assert set(segs) == {"device=m", "device=w"}
    on_m = [(plan, arm, n, yes) for plan, device, arm, n, yes in SPLIT_BY_DEVICE if device == "m"]
    on_w = [(plan, arm, n, yes) for plan, device, arm, n, yes in SPLIT_BY_DEVICE if device == "w"]
    for arm in ("A", "B"):
        mean, count = weighed_rate(on_m, arm)
        assert segs["device=m"].expected[arm] == pytest.approx(centre(mean, count), abs=1e-9)
        mean, count = weighed_rate(on_w, arm)
        assert segs["device=w"].expected[arm] == pytest.approx(centre(mean, count), abs=1e-9)
    assert weighed_rate(on_m, "A")[0] == pytest.approx(0.40, abs=1e-9)
    assert weighed_rate(on_w, "A")[0] == pytest.approx(0.50, abs=1e-9)
    assert leader(segs["device=m"]) == "B"
    assert leader(segs["device=w"]) == "A"


# Both properties hand out the arms. The set holds half its units in each plan and device, but its
# plan-device cells are 500, 700, 700, 500 of 2,400: the weights match each property's share, not
# those cells. Each arm's counts factor (A: 300 x 200 = 600 x 100), so raking makes its four cells a
# quarter each, since its counts were chosen so. A 0.40, B 0.44; pooled, A leads 0.525 to 0.315.
BOTH_HAND_OUT = [
    ("pro", "m", "A", 300, 120),
    ("pro", "w", "A", 600, 420),
    ("free", "m", "A", 100, 10),
    ("free", "w", "A", 200, 80),
    ("pro", "m", "B", 200, 88),
    ("pro", "w", "B", 100, 74),
    ("free", "m", "B", 600, 84),
    ("free", "w", "B", 300, 132),
]


def test_arms_handed_out_by_two_properties_are_weighed_to_both():
    table = by_device(BOTH_HAND_OUT)
    plain = bandit_weights(table, **SAID)
    w = bandit_weights(table, **SAID, vary_by=["plan", "device"])

    cells = [((plan, device), arm, n, yes) for plan, device, arm, n, yes in BOTH_HAND_OUT]
    target = {(plan, device): 0.25 for plan in ("pro", "free") for device in ("m", "w")}
    assert plain.expected["A"] == pytest.approx((630 + 0.5) / 1201, abs=1e-9)
    assert plain.expected["B"] == pytest.approx((378 + 0.5) / 1201, abs=1e-9)
    for arm, hand in (("A", 0.40), ("B", 0.44)):
        mean, count = weighed_rate(cells, arm, target)
        assert mean == pytest.approx(hand, abs=1e-9)
        assert w.expected[arm] == pytest.approx(centre(mean, count), abs=1e-9)
    assert w.segments == ()
    assert shares(w)["B"] > shares(w)["A"]
    assert weighed_notes(w) == [
        ("compared_within_property", {"properties": ["plan", "device"], "raw": []})
    ]


# Units with no plan are a bin of their own: 600 units in each of free, none and pro.
NO_PLAN = [
    ("free", "A", 100, 10),
    (None, "A", 500, 250),
    ("pro", "A", 200, 60),
    ("free", "B", 500, 70),
    (None, "B", 100, 54),
    ("pro", "B", 400, 136),
]


def test_units_without_a_value_form_a_bin_of_their_own():
    """A: 0.10 free, 0.50 without a plan, 0.30 pro; B: 0.14, 0.54, 0.34. Each bin holds 600 units,
    so the three bins weigh evenly: A 0.30 and B 0.34. Sharing a bin with a plan would give that
    bin 1,200 units, and the weights would move.
    """
    table = dealt([(plan, arm, cell(n, yes)) for plan, arm, n, yes in NO_PLAN], "plan", goal="y")
    w = bandit_weights(table, **SAID, vary_by=["plan"])

    for arm, hand in (("A", 0.30), ("B", 0.34)):
        mean, count = weighed_rate(NO_PLAN, arm)
        assert mean == pytest.approx(hand, abs=1e-9)
        assert w.expected[arm] == pytest.approx(centre(mean, count), abs=1e-9)
    assert w.segments == ()
    assert weighed_notes(w) == [("compared_within_property", {"properties": ["plan"], "raw": []})]


# Number goal on plan: A is 1.0 on pro (300 units) and 0.5 on free (100); B 0.5 on pro (100) and
# 1.5 on free (300). Each plan's values are its shift one up and one down in turn.
NUMBER_CELLS = [
    ("pro", "A", 300, 1.0),
    ("pro", "B", 100, 0.5),
    ("free", "A", 100, 0.5),
    ("free", "B", 300, 1.5),
]


def number_moments(cells, arm):
    """(mean, variance of the mean) of `arm`'s weighed values from (bin, arm, n, shift) cells: a
    value is its shift one up and one down in turn, and each unit weighs its bin's total over the
    arm's units there. The variance of the mean is the weighed variance over the effective count."""
    totals = {}
    for key, _, n, _ in cells:
        totals[key] = totals.get(key, 0) + n
    xs, ws = [], []
    for key, one_arm, n, shift in cells:
        if one_arm != arm:
            continue
        for k in range(n):
            xs.append(shift + (1.0 if k % 2 == 0 else -1.0))
            ws.append(totals[key] / n)
    total = sum(ws)
    mean = sum(w * x for w, x in zip(ws, xs, strict=True)) / total
    var = sum(w * (x - mean) ** 2 for w, x in zip(ws, xs, strict=True)) / total
    effective = total * total / sum(w * w for w in ws)
    return mean, var / effective


def test_a_number_goal_handed_out_by_a_property_has_the_weighed_mean_and_its_chance():
    """A's weighed mean is 0.5 * 1.0 + 0.5 * 0.5 = 0.75 and B's 0.5 * 0.5 + 0.5 * 1.5 = 1.0, so B
    leads. Within pro A leads, 1.0 to 0.5, and within free B leads, 1.5 to 0.5: one bin each, so
    those are the raw means. B's chance of the best is the normal chance of its mean over A's:
    the difference over the root of the two variances of the means.
    """
    numbers = [
        (plan, arm, [shift + (1.0 if k % 2 == 0 else -1.0) for k in range(n)])
        for plan, arm, n, shift in NUMBER_CELLS
    ]
    table = dealt(numbers, "plan", goal="c")
    w = bandit_weights(table, **NUMBER, vary_by=["plan"])

    mean_a, var_a = number_moments(NUMBER_CELLS, "A")
    mean_b, var_b = number_moments(NUMBER_CELLS, "B")
    assert mean_a == pytest.approx(0.75, abs=1e-9)
    assert mean_b == pytest.approx(1.0, abs=1e-9)
    assert w.expected["A"] == pytest.approx(mean_a, abs=1e-9)
    assert w.expected["B"] == pytest.approx(mean_b, abs=1e-9)
    chance_b = norm.cdf((mean_b - mean_a) / (var_a + var_b) ** 0.5)
    assert w.chance_right_pick["B"] == pytest.approx(chance_b, abs=1e-3)
    segs = {one.segment: one for one in w.segments}
    assert set(segs) == {"plan=free", "plan=pro"}
    assert segs["plan=pro"].expected["A"] == pytest.approx(1.0, abs=1e-9)
    assert segs["plan=pro"].expected["B"] == pytest.approx(0.5, abs=1e-9)
    assert leader(segs["plan=free"]) == "B"
    assert leader(segs["plan=pro"]) == "A"


def test_arms_spread_alike_over_a_property_have_no_weighed_note():
    """Each plan has 200 units of each arm, so no property hands out the arms: no note is due."""
    w = bandit_weights(FLIPPED, **SAID, vary_by=["plan"])

    assert weighed_notes(w) == []


# (plan, size, arm, units, mean, constant?) cells of a number goal split on size. A leads on s
# (1.0 to 0.8) and B on l (0.5 to 0.8), so the sides do not join again. Each plan's values
# alternate one up and one down. On each size A and B hold 160 units (A 120 on pro, B 120 on
# free), so raking gives both plans equal weight. Each arm's mean is the same on pro and free.
VARIANCE_SPLIT = [
    ("pro", "s", "A", 120, 1.0, False),
    ("free", "s", "A", 40, 1.0, False),
    ("pro", "s", "B", 40, 0.8, False),
    ("free", "s", "B", 120, 0.8, False),
    ("pro", "l", "A", 120, 0.5, False),
    ("free", "l", "A", 40, 0.5, False),
    ("pro", "l", "B", 40, 0.8, False),
    ("free", "l", "B", 120, 0.8, False),
]

# Every cell is constant, so no arm has any spread and only the floor gives a variance. A leads
# on s (1.0 to 0.5) and B on l (0.65 to 0.85).
FLOOR_SPLIT = [
    ("pro", "s", "A", 120, 1.0, True),
    ("free", "s", "A", 40, 1.0, True),
    ("pro", "s", "B", 40, 0.5, True),
    ("free", "s", "B", 120, 0.5, True),
    ("pro", "l", "A", 120, 0.65, True),
    ("free", "l", "A", 40, 0.65, True),
    ("pro", "l", "B", 40, 0.85, True),
    ("free", "l", "B", 120, 0.85, True),
]


def number_split_table(cells):
    """A table of (plan, size, arm, units, mean, constant?) cells with a number goal `c`."""
    rows = []
    for plan, size, arm, n, mean, constant in cells:
        values = [mean if constant else mean + (1.0 if k % 2 == 0 else -1.0) for k in range(n)]
        rows.append((plan, size, arm, values))
    return dealt(rows, "plan", "size", goal="c")


def side_cells(cells, size):
    """(plan, arm, units, mean) cells of one size, as `number_moments` takes them."""
    return [(plan, arm, n, mean) for plan, one, arm, n, mean, _ in cells if one == size]


def test_a_number_split_is_not_found_at_its_weighed_variance():
    """A's difference over size is 1.0 - 0.5 = 0.5 and B's is 0.8 - 0.8 = 0: their gap is 0.5.
    Each weighed mean has variance 1/120 on a side (a spread of 1 over an effective count of 120),
    so the difference has variance 1/60 for each arm. Cochran's Q is 0.5^2 / (2/60) = 7.5, with
    chance 0.0062 on one degree of freedom. Two splits are tested, so the limit is 0.01 / 2 = 0.005:
    7.5 stays above it, so no group. Unweighed, over 160 units a side, Q is 10 with chance 0.0016,
    below it: a group would be found.
    """
    small, large = side_cells(VARIANCE_SPLIT, "s"), side_cells(VARIANCE_SPLIT, "l")
    diff, var = {}, {}
    for arm in ("A", "B"):
        mean_s, var_s = number_moments(small, arm)
        mean_l, var_l = number_moments(large, arm)
        diff[arm] = mean_s - mean_l
        var[arm] = var_s + var_l
    assert diff["A"] == pytest.approx(0.5, abs=1e-9)
    assert diff["B"] == pytest.approx(0.0, abs=1e-9)
    assert var["A"] == pytest.approx(1 / 60, abs=1e-12)
    q = (diff["A"] - diff["B"]) ** 2 / (var["A"] + var["B"])
    assert q == pytest.approx(7.5, abs=1e-9)
    assert chi2.sf(q, 1) == pytest.approx(0.0062, abs=1e-4)
    assert chi2.sf(10, 1) == pytest.approx(0.0016, abs=1e-4)

    w = bandit_weights(number_split_table(VARIANCE_SPLIT), **NUMBER, vary_by=["plan", "size"])

    assert w.segments == ()


def test_a_number_split_with_no_spread_is_found_at_the_floor():
    """Every value is constant, so each weighed variance is 0 and the floor stands in for it: 1e-12
    times the variance of all values, over an effective count of 120 on each side. A's difference
    is 1.0 - 0.65 = 0.35 and B's is 0.5 - 0.85 = -0.35. Each arm's variance is two sides of
    floor / 120, so Q = 0.7^2 / (4 floor / 120) = 14.7 / floor, with chance 0 on one degree of
    freedom: the split on size is found, and no chance is NaN.
    """
    table = number_split_table(FLOOR_SPLIT)
    floor = 1e-12 * np.var(table["c"].to_numpy())
    diff_a, diff_b = 1.0 - 0.65, 0.5 - 0.85
    var_a = var_b = 2 * floor / 120
    q = (diff_a - diff_b) ** 2 / (var_a + var_b)
    assert q == pytest.approx(14.7 / floor, rel=1e-9)
    assert chi2.sf(q, 1) < 1e-12

    w = bandit_weights(table, **NUMBER, vary_by=["plan", "size"])

    assert {one.segment for one in w.segments} == {"size=l", "size=s"}
    assert all(np.isfinite(chance) for chance in w.chance_right_pick.values())


NO_SHARED_CELL = [
    ("x", 1, "A", 163, 81),
    ("x", 2, "A", 107, 15),
    ("y", 1, "A", 117, 15),
    ("y", 2, "B", 46, 24),
]


def raked_rate(cells, arm):
    """`arm`'s yes rate and effective count from (plan, size, arm, n, yes) cells, raked: its units
    weigh so that each plan and each size hold the share that all arms' units hold there."""
    total = {}
    for plan, size, _, n, _ in cells:
        total[(plan, size)] = total.get((plan, size), 0) + n
    mine = [(plan, size, n, yes) for plan, size, one, n, yes in cells if one == arm]
    n = np.array([m[2] for m in mine], dtype=float)
    y = np.array([m[3] for m in mine], dtype=float)
    w = np.ones(len(mine))
    for _ in range(200):
        for axis in (0, 1):
            want, have = {}, {}
            for key, count in total.items():
                want[key[axis]] = want.get(key[axis], 0) + count
            for i, m in enumerate(mine):
                have[m[axis]] = have.get(m[axis], 0) + w[i] * n[i]
            sum_want, sum_have = sum(want.values()), sum(have.values())
            for i, m in enumerate(mine):
                w[i] *= (want[m[axis]] / sum_want) / (have[m[axis]] / sum_have)
    mean = (w * y).sum() / (w * n).sum()
    return mean, (w * n).sum() ** 2 / (w * w * n).sum()


def test_with_no_cell_shared_by_two_arms_the_arm_with_fewer_results_leaves():
    """A has 387 units, B 46, and no cell holds both. The arm with fewer results, B, leaves; A is
    raked to the plan and size shares of all units, B's included. Had A left instead, B would be
    weighed alone and A's rate would stay 111 of 387: 0.2868 raw, 0.2874 expected.
    """
    w = bandit_weights(frame(NO_SHARED_CELL, "plan", "size"), **SAID, vary_by=["plan", "size"])

    assert w.expected["A"] == pytest.approx(centre(*raked_rate(NO_SHARED_CELL, "A")), abs=1e-5)
    assert w.expected["B"] == pytest.approx(centre(24 / 46, 46), abs=1e-9)


def test_the_goal_and_the_bar_are_weighed_over_the_property_that_hands_out_the_arms():
    """On visit 1, A has 100 units and B 900; on visit 2 the other way round. Raw, A leads the
    goal y (0.46 against 0.18) and both clear the bar z at 0.90 (0.935 and 0.966). Weighed over
    the visits, the goal is 0.30 for A and 0.34 for B, and the bar leaves A (chance 0.07) and
    passes B (0.76), so B leads.
    """
    table = two_rates(
        [
            (1, "A", 100, 10, 80),
            (1, "B", 900, 126, 882),
            (2, "A", 900, 450, 855),
            (2, "B", 100, 54, 84),
        ]
    ).rename({"plan": "visits"})
    said = SAID | {"metrics": [incr.conversion("y"), incr.conversion("z")]}
    goal = [(1, "A", 100, 10), (1, "B", 900, 126), (2, "A", 900, 450), (2, "B", 100, 54)]

    plain = bandit_weights(table, **said, require={"z": {"at_least": 0.90}})
    w = bandit_weights(table, **said, require={"z": {"at_least": 0.90}}, vary_by=["visits"])

    assert plain.expected["A"] == pytest.approx(centre(0.46, 1000), abs=1e-9)
    assert w.expected["A"] == pytest.approx(centre(*weighed_rate(goal, "A")), abs=1e-9)
    assert w.expected["B"] == pytest.approx(centre(*weighed_rate(goal, "B")), abs=1e-9)
    assert w.chance_clears_bar["A"] < w.chance_clears_bar["B"]


def test_an_arm_with_too_few_bar_results_is_not_weighed_even_with_enough_goal_results():
    """Arm C has 40 goal results over both visits but only nine bar results, below the ten the bar
    needs. C is not compared, so it keeps its raw rate of 0.45 (18 of 40). Counting only the goal
    would compare C and weigh it too.
    """
    cells = [
        (1, "A", 100, 10, 80),
        (1, "B", 900, 126, 882),
        (2, "A", 900, 450, 855),
        (2, "B", 100, 54, 84),
        (1, "C", 30, 9, 9),
        (2, "C", 10, 9, 0),
    ]
    goal = [(visit, arm, cell(n, yes)) for visit, arm, n, yes, _ in cells]
    table = dealt(goal, "visits", goal="y")
    bar = []
    for _, arm, n, _, results in cells:
        if arm == "C":
            bar += [1] * results + [None] * (n - results)
        else:
            bar += cell(n, results)
    table = table.with_columns(z=pl.Series(bar, dtype=pl.Int64))
    said = SAID | {"metrics": [incr.conversion("y"), incr.conversion("z", missing="skip")]}

    w = bandit_weights(table, **said, require={"z": {"at_least": 0.90}}, vary_by=["visits"])

    assert w.expected["C"] == pytest.approx(centre(18 / 40, 40), abs=1e-9)
