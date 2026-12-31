"""A condition on a unit's properties, and whether a unit meets it."""

from decimal import Decimal

import numpy as np
import polars as pl
import pytest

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


def test_vary_by_beside_sums_or_a_summary_is_refused():
    sums = {"a": {"y": rate(4000, 600)}, "b": {"y": rate(4000, 1200)}}
    summary = incr.summarize(TABLE, arm="arm", unit="id", metrics=[incr.conversion("y")])

    for arms in (sums, summary):
        with pytest.raises(incr.IncrementError) as caught:
            bandit_weights(arms, maximize="y", vary_by=["plan"])
        assert (caught.value.code, caught.value.field) == ("unsupported", "vary_by")
        assert caught.value.route
