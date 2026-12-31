"""A condition on a unit's properties, and whether a unit meets it."""

from decimal import Decimal

import numpy as np
import pytest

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
