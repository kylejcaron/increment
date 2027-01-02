"""How units got their arms, and how often results are looked at: plain values, checked at once."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import date
from decimal import Decimal, InvalidOperation
from numbers import Integral, Number
from typing import Any, ClassVar

from increment.errors import (
    check_choice,
    check_count,
    check_fraction,
    check_number,
    check_text,
    keep,
    refuse,
    renamed,
)

SCHEMES = ("independent", "blocked", "fixed_counts", "quota", "adaptive")
ADJUSTMENTS = ("iptw", "aipw", "dml", "unadjusted")
COVARIATES_MISSING = ("refuse", "indicator", "pattern", "skip", "model")
LEARNED = ("propensity", "outcome")  # what a design may bring its own model of
LEARNER = "a function without arguments that makes your model, with fit and predict"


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


def _as_given(design: object) -> str:
    """The call that makes it, without the options that are not set."""
    held = ((one.name, getattr(design, one.name)) for one in fields(design))
    given = ", ".join(f"{name}={value!r}" for name, value in held if value is not None)
    return f"incr.{type(design).__name__}({given})"


@renamed
@dataclass(frozen=True, slots=True, kw_only=True)
class Randomized:
    """Units, or whole clusters, were assigned to arms at random."""

    allocation: Mapping[Any, float] | None = field(default=None, hash=False)
    # planned weight of every arm; only their proportions count. None: arm sizes are not checked
    # One of SCHEMES. Shares alone mean "independent": each unit, or cluster, drawn on its own at
    # shares that did not change. Arm sizes are checked, and looks allowed, under that one only.
    scheme: str = "independent"
    cluster: str | None = None  # the column of the clusters that were assigned; None: units were

    kind: ClassVar[str] = "randomized"
    __repr__ = _as_given

    def __post_init__(self) -> None:
        _check_assignment(self)


@renamed
@dataclass(frozen=True, slots=True, kw_only=True)
class Encouragement:
    """Units were encouraged at random, and chose for themselves whether to take it up."""

    uptake: str  # the 0/1 column of who took it up
    uptake_days: int | None = None  # days after exposure in which taking up counts; None: ever
    exclusion: str | None = None  # why encouragement works only through uptake, in your words
    one_sided: bool = False  # True: control had no way to take it up, and data must show none
    min_first_stage_z: float = 4.0  # uptake's z below which the effect on takers is withheld
    allocation: Mapping[Any, float] | None = field(default=None, hash=False)  # as in Randomized
    scheme: str = "independent"
    cluster: str | None = None

    kind: ClassVar[str] = "encouragement"
    __repr__ = _as_given

    def __post_init__(self) -> None:
        check_text("uptake", self.uptake)
        if self.uptake_days is not None:
            keep(self, uptake_days=check_count("uptake_days", self.uptake_days))
        if self.exclusion is not None:
            check_text("exclusion", self.exclusion, "the reason, in a sentence")
        if not isinstance(self.one_sided, bool):
            route = "one_sided=True or one_sided=False"
            refuse("invalid_option", field="one_sided", value=self.one_sided, route=route)
        least = check_number("min_first_stage_z", self.min_first_stage_z, above=0.0)
        keep(self, min_first_stage_z=least)
        _check_assignment(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class Interleaved:
    """Every unit saw both arms in one merged list; an outcome is credited to the arm that placed its item."""

    first_picks: Mapping[Any, int] | None = field(default=None, hash=False)
    # arm -> the competing pairs in which its item was placed first, over every merged list that is
    # read, clicked or not
    kind: ClassVar[str] = "interleaved"
    __repr__ = _as_given

    def __post_init__(self) -> None:
        if self.first_picks is not None:
            keep(self, first_picks=_picks(self.first_picks))


def _picks(given: object) -> dict[str, int]:
    """The two arms' counts under text labels."""
    pairs = given.items() if isinstance(given, Mapping) else ()
    picks = {label(arm): count for arm, count in pairs}
    counts = picks.values()
    whole = all(isinstance(n, Integral) and not isinstance(n, bool) and n >= 0 for n in counts)
    if len(picks) != 2 or len(pairs) != 2 or None in picks or not whole:
        route = "first_picks={'<control>': <pairs it placed first>, '<the other ranker>': <pairs>}"
        reason = "it is the count, 0 or more, of each of the two rankers"
        refuse("invalid_option", field="first_picks", value=given, route=route, reason=reason)
    return {arm: int(count) for arm, count in picks.items()}


@renamed
@dataclass(frozen=True, slots=True, kw_only=True)
class Observational:
    """Units chose their arm; the covariates in `adjust` are declared to explain the choice."""

    adjust: Sequence[str] = ()  # columns known before the choice; only "unadjusted" has none
    method: str = "iptw"  # one of ADJUSTMENTS; the slope of "dml" is not the average effect
    missing: str = "refuse"  # what a missing covariate means: one of COVARIATES_MISSING
    min_overlap: float = 0.01  # the smallest chance of an arm that a unit may have
    trim: bool = False  # True: leave out the units below `min_overlap`, and say who is left
    max_imbalance: float | None = None  # refused above it; None: only noted
    folds: int | None = None  # "aipw" and "dml" only, where None is 5
    propensity: Callable | None = None  # makes your own model of the choice, with fit and predict
    outcome: Callable | None = None  # the same for the outcome; "aipw" and "dml" only
    cluster: str | None = None  # the column of groups whose units are not independent

    kind: ClassVar[str] = "observational"
    __repr__ = _as_given

    def __post_init__(self) -> None:
        check_choice("method", self.method, ADJUSTMENTS)
        columns = self.adjust
        listed = isinstance(columns, Sequence) and not isinstance(columns, str)
        plain = self.method == "unadjusted"
        if plain and not (listed and not columns):
            route, reason = "without adjust= or method='iptw'", "'unadjusted' adjusts for nothing"
            refuse("conflicting_option", field="adjust", value=columns, route=route, reason=reason)
        named = listed and columns and all(isinstance(one, str) and one.strip() for one in columns)
        if not plain and (not named or len(set(columns)) < len(columns)):
            route, reason = "adjust=['<column>']", "it is a list of columns, each once"
            refuse("invalid_option", field="adjust", value=columns, route=route, reason=reason)
        keep(self, adjust=tuple(columns))
        check_choice("missing", self.missing, COVARIATES_MISSING)
        keep(self, min_overlap=check_number("min_overlap", self.min_overlap, above=0.0))
        if self.min_overlap >= 0.5:
            value, allowed = self.min_overlap, "a number above 0 and below one half"
            route = "min_overlap=0.01"
            refuse("out_of_range", field="min_overlap", value=value, allowed=allowed, route=route)
        if not isinstance(self.trim, bool):
            refuse("invalid_option", field="trim", value=self.trim, route="trim=True or trim=False")
        if self.max_imbalance is not None:
            keep(self, max_imbalance=_limit("max_imbalance", self.max_imbalance))
        if self.cluster is not None:
            check_text("cluster", self.cluster)
        _check_models(self)


def _limit(field: str, value: object) -> float:
    """A finite number that is zero or more."""
    return (
        0.0 if value == 0 and not isinstance(value, bool) else check_number(field, value, above=0)
    )


def _check_models(design: Observational) -> None:
    """The options of the fitted models against the method that fits them."""
    crossed = design.method in ("aipw", "dml")
    for name in ("folds", "outcome"):
        if getattr(design, name) is not None and not crossed:
            route, value = f"method='aipw' or without {name}=", getattr(design, name)
            refuse("conflicting_option", field=name, value=value, route=route)
    if design.folds is not None:
        keep(design, folds=check_count("folds", design.folds, least=2))
    for name in LEARNED:
        value = getattr(design, name)
        if value is not None and not callable(value):
            refuse("invalid_option", field=name, value=value, route=f"{name}=<{LEARNER}>")
    if design.missing == "pattern" and crossed:
        route, reason = "method='iptw' or missing='indicator'", "only the weights have patterns"
        refuse("conflicting_option", field="missing", value="pattern", route=route, reason=reason)
    models = {"iptw": ("propensity",), "unadjusted": ()}.get(design.method, LEARNED)
    lacking = [name for name in models if getattr(design, name) is None]
    if design.missing == "model" and lacking:
        route = ", ".join(f"{name}=<{LEARNER}>" for name in lacking) + " or missing='indicator'"
        reason = "only a model of your own can be given missing values"
        refuse("missing_option", field=lacking[0], value=None, route=route, reason=reason)


@dataclass(frozen=True, slots=True, kw_only=True)
class Sequential:
    """A plan to look at results more than once and still stop at any look.

    `method="exact"` holds at every look, however few the users, and serves conversions only. It
    costs users: to find +10% on a 10% rate, 4.6 times as many at most as one test at the end, or 3.8
    times with `baseline_rate=`; more for a rarer conversion or a smaller lift. `"asymptotic"` needs
    1.7 times as many there, and 20 users in each arm before it says anything.
    """

    method: str  # "exact" or "asymptotic"
    expected_units: int | None = None
    # asymptotic only: about how many users you expect in control and one treatment arm together,
    # where the interval is narrowest. An analysis needs it; sizing finds it
    baseline_rate: float | None = None  # exact only: control's rate you expect; it moves power only
    segments: Mapping[str, Sequence[Any]] | None = field(default=None, hash=False)
    # segment column -> its values, fixed before any outcome is read
    looks: int = 14  # looks planned; read only when sizing

    kind: ClassVar[str] = "sequential"
    __repr__ = _as_given

    def __post_init__(self) -> None:
        check_choice("method", self.method, ("exact", "asymptotic"))
        for name, method in (("expected_units", "asymptotic"), ("baseline_rate", "exact")):
            if getattr(self, name) is not None and self.method != method:
                route, value = f"method={method!r} or without {name}=", getattr(self, name)
                refuse("conflicting_option", field=name, value=value, route=route)
        if self.expected_units is not None:
            keep(self, expected_units=check_count("expected_units", self.expected_units, 2))
        if self.baseline_rate is not None:
            keep(self, baseline_rate=check_fraction("baseline_rate", self.baseline_rate, 0.1))
        keep(self, looks=check_count("looks", self.looks))
        if self.segments is not None:
            keep(self, segments=_segments(self.segments))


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
        keep(design, allocation=_shares(design.allocation))
    if design.scheme is None:
        keep(design, scheme="independent")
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
