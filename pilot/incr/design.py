"""How units got their arms, and how often results are looked at: plain values, checked at once."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from numbers import Number
from typing import ClassVar

from incr.errors import (
    check_choice,
    check_count,
    check_fraction,
    check_number,
    check_text,
    refuse,
)

SCHEMES = ("independent", "blocked", "fixed_counts", "quota", "adaptive")


def label(value: object) -> str | None:
    """An arm or segment label as text; None if it is no label.

    A boolean is "true" or "false", and a whole float reads as the integer it equals, because a
    library may turn integers into floats beside a null. The one rule for labels: reading a table and declaring a control or a share must agree.
    """
    value = value.item() if type(value).__module__ == "numpy" and hasattr(value, "item") else value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer() and abs(value) < 2**63:
        value = int(value)
    return str(value) if isinstance(value, str | Number | date) and value == value else None


def in_order(labels: Iterable[str]) -> list[str]:
    """Labels in the order rows show them: numbers by size, then the rest as text."""

    def place(text: str) -> tuple[bool, Decimal | int, str]:
        try:
            number = Decimal(text)
        except InvalidOperation:
            return True, 0, text
        reads = number.is_finite() and "_" not in text  # Python alone reads 1_0 as ten
        return (False, number, text) if reads else (True, 0, text)

    return sorted(labels, key=place)


def _set(design: object, **values: object) -> None:
    """Store checked values on a frozen declaration."""
    for name, value in values.items():
        object.__setattr__(design, name, value)


@dataclass(frozen=True, slots=True, kw_only=True)
class Randomized:
    """Units, or whole clusters, were assigned to arms at random."""

    allocation: Mapping[str, float] | None = field(default=None, hash=False)
    # planned weight of every arm; only their proportions count. None: arm sizes are not checked
    scheme: str | None = None  # one of SCHEMES; None: not declared, so arm sizes are not checked
    cluster: str | None = None  # the column of the clusters that were assigned; None: units were

    kind: ClassVar[str] = "randomized"

    def __post_init__(self) -> None:
        _check_assignment(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class Encouragement:
    """Units were encouraged at random, and chose for themselves whether to take it up."""

    uptake: str  # the 0/1 column of who took it up
    uptake_days: int | None = None  # days after exposure in which taking up counts; None: ever
    exclusion: str | None = None  # why encouragement works only through uptake, in your words
    one_sided: bool = False  # True: control had no way to take it up, and data must show none
    min_first_stage_z: float = 4.0  # uptake's z below which the effect on takers is withheld
    allocation: Mapping[str, float] | None = field(default=None, hash=False)  # as in Randomized
    scheme: str | None = None
    cluster: str | None = None

    kind: ClassVar[str] = "encouragement"

    def __post_init__(self) -> None:
        check_text("uptake", self.uptake)
        if self.uptake_days is not None:
            _set(self, uptake_days=check_count("uptake_days", self.uptake_days))
        if self.exclusion is not None:
            check_text("exclusion", self.exclusion, "the reason, in a sentence")
        if not isinstance(self.one_sided, bool):
            route = "one_sided=True or one_sided=False"
            refuse("invalid_option", field="one_sided", value=self.one_sided, route=route)
        least = check_number("min_first_stage_z", self.min_first_stage_z, above=0.0)
        _set(self, min_first_stage_z=least)
        _check_assignment(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class Observational:
    """Units chose their arm; the covariates in `adjust` are declared to explain the choice."""

    adjust: tuple[str, ...]
    seed: int | None = None  # of what the estimate draws; the same seed gives the same result

    kind: ClassVar[str] = "observational"

    def __post_init__(self) -> None:
        columns = self.adjust
        listed = isinstance(columns, Sequence) and not isinstance(columns, str)
        named = listed and columns and all(isinstance(one, str) and one.strip() for one in columns)
        if not named or len(set(columns)) < len(columns):
            route, reason = "adjust=['<column>']", "it is a list of columns, each once"
            refuse("invalid_option", field="adjust", value=columns, route=route, reason=reason)
        _set(self, adjust=tuple(columns))
        if self.seed is not None:
            _set(self, seed=check_count("seed", self.seed, least=0))


@dataclass(frozen=True, slots=True, kw_only=True)
class Sequential:
    """A plan to look at results more than once and still stop at any look."""

    method: str  # "exact" or "asymptotic"
    expected_units: int | None = None  # asymptotic only, where None becomes 5000: all arms together
    baseline_rate: float | None = None  # exact only: control's rate you expect; it moves power only
    segments: Mapping[str, tuple[str, ...]] | None = field(default=None, hash=False)
    # segment column -> its values, fixed before any outcome is read
    looks: int = 14  # looks planned; read only when sizing

    kind: ClassVar[str] = "sequential"

    def __post_init__(self) -> None:
        check_choice("method", self.method, ("exact", "asymptotic"))
        for name, method in (("expected_units", "asymptotic"), ("baseline_rate", "exact")):
            if getattr(self, name) is not None and self.method != method:
                route, value = f"method={method!r} or without {name}=", getattr(self, name)
                refuse("conflicting_option", field=name, value=value, route=route)
        if self.expected_units is not None:
            _set(self, expected_units=check_count("expected_units", self.expected_units, 2))
        elif self.method == "asymptotic":
            _set(self, expected_units=5000)
        if self.baseline_rate is not None:
            _set(self, baseline_rate=check_fraction("baseline_rate", self.baseline_rate, 0.1))
        _set(self, looks=check_count("looks", self.looks))
        if self.segments is not None:
            _set(self, segments=_segments(self.segments))


def _segments(given: object) -> dict[str, tuple[str, ...]]:
    """Segment columns with their values as distinct labels."""
    route, reason = "segments={'<column>': ['<value>']}", "it lists each column's values, each once"
    if not isinstance(given, Mapping) or not given:
        refuse("invalid_option", field="segments", value=given, route=route, reason=reason)
    found = {}
    for column, values in given.items():
        labels = tuple(map(label, values)) if isinstance(values, list | tuple) else ()
        distinct = labels and None not in labels and len(set(labels)) == len(labels)
        if not distinct or not isinstance(column, str):
            refuse("invalid_option", field="segments", value=column, route=route, reason=reason)
        found[column] = labels
    return found


def _check_assignment(design: Randomized | Encouragement) -> None:
    """Check the allocation, the scheme and the cluster; keep the shares under text labels."""
    if design.allocation is not None:
        _set(design, allocation=_shares(design.allocation))
    if design.scheme is not None:
        check_choice("scheme", design.scheme, SCHEMES)
    if design.cluster is not None:
        check_text("cluster", design.cluster)


def _shares(given: object) -> dict[str, float]:
    """An allocation as label to positive weight."""
    route, reason = "allocation={'<arm>': 0.5}", "it is the share of every arm, control included"
    if not isinstance(given, Mapping) or not given:
        refuse("invalid_option", field="allocation", value=given, route=route, reason=reason)
    shares = {label(arm): weight for arm, weight in given.items()}
    if None in shares or len(shares) < len(given):
        reason = "every arm needs a label of its own, and labels are read as text"
        refuse("invalid_option", field="allocation", value=given, route=route, reason=reason)
    return {
        arm: check_number("allocation", weight, above=0.0, route=route)
        for arm, weight in shares.items()
    }
