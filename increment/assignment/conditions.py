"""A condition on what is known of a unit, and whether a unit meets it.

A condition is a list of texts, or a range: a dict with ``at_least``, ``below`` or both.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import cast


def kind_of(value: object) -> str | None:
    """``"text"``, ``"truth"``, ``"number"`` (finite), or ``None`` for any other value."""
    if isinstance(value, str):
        return "text"
    # NumPy's own kinds, by name: its truth value ("bool" or "bool_" by version) is no bool,
    # and its duration passes for a Real.
    kind = type(value)
    numpy_kind = kind.__name__ if kind.__module__ == "numpy" else None
    if isinstance(value, bool) or numpy_kind in ("bool", "bool_"):
        return "truth"
    if numpy_kind == "timedelta64" or not isinstance(value, (numbers.Real, Decimal)):
        return None
    try:
        finite = math.isfinite(float(value))
    except (OverflowError, ValueError):
        return None
    return "number" if finite else None


def meets(when: Mapping[str, object], properties: Mapping[str, object]) -> bool:
    """Whether every property ``when`` names meets its condition; an absent one meets none."""
    return all(_meets_one(condition, properties.get(name)) for name, condition in when.items())


def _meets_one(condition: object, value: object) -> bool:
    kind = kind_of(value)
    if kind is None:
        return False
    if isinstance(condition, list):
        if kind == "truth":
            return ("true" if value else "false") in condition
        return kind == "text" and value in condition
    if kind == "text":
        return False
    bounds = cast("Mapping[str, float]", condition)
    number = float(cast("float", value))
    return bounds.get("at_least", -math.inf) <= number < bounds.get("below", math.inf)


def key_of(when: Mapping[str, object], order: Sequence[str]) -> str:
    """The conditions as one text, such as ``plan=pro & 6<=visits<9``, in the order of ``order``."""
    return " & ".join(_key_of_one(name, when[name]) for name in order if name in when)


def _key_of_one(name: str, condition: object) -> str:
    if isinstance(condition, list):
        return f"{name}={'|'.join(condition)}"
    bounds = cast("Mapping[str, float]", condition)
    text = {side: str(bound).removesuffix(".0") for side, bound in bounds.items()}
    if "below" not in text:
        return f"{name}>={text['at_least']}"
    if "at_least" not in text:
        return f"{name}<{text['below']}"
    return f"{text['at_least']}<={name}<{text['below']}"
