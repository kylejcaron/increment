"""Assertions that the warehouse and dataframe switchback routes report the same percent lift."""

from __future__ import annotations

from typing import Any

import pytest


def assert_lift_agrees(warehouse: Any, frame: Any) -> None:
    """Assert both routes report the same relative error, lift value, open side and bounds."""
    assert warehouse.relative_unavailable_reason == frame.relative_unavailable_reason
    assert warehouse.relative_error_code == frame.relative_error_code
    assert warehouse.relative_error_context == frame.relative_error_context
    if frame.lift is None:
        assert warehouse.lift is None
        return
    assert warehouse.lift is not None
    assert warehouse.lift.open_side == frame.lift.open_side
    for attribute in ("value", "lb", "ub"):
        expected = getattr(frame.lift, attribute)
        actual = getattr(warehouse.lift, attribute)
        if expected is None:
            assert actual is None
        else:
            assert actual == pytest.approx(expected, rel=1e-12)
