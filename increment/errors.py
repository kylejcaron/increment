"""Refusals: their classes, the table of codes, and the argument checks every file shares."""

import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from functools import partial, wraps
from numbers import Integral, Number, Rational, Real
from typing import TYPE_CHECKING, NoReturn

LARGEST = sys.float_info.max
ALTERNATIVES = ("two-sided", "greater", "less")
SHOWN = 20  # labels a message lists: a column of more may be the wrong one, such as an address


class IncrementError(Exception):
    """A refused request: a stable code, the field and value at fault, and the call that works.

    `details` holds further named values when one does not tell the whole story.
    """

    def __init__(
        self,
        code: str,
        *,
        field: str,
        value: object,
        allowed: object = None,
        route: str | None = None,
        reason: str | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        self.code, self.field, self.value = code, field, value
        self.allowed, self.route, self.reason = allowed, route, reason
        self.details = dict(details or {})
        super().__init__(self._message())

    def _message(self) -> str:
        """The fault in the first line; then what is allowed, what to try and the code."""
        absent = self.code == "missing_option" and self.value is None
        given = f"{self.field}= is missing" if absent else f"{self.field}={self.value!r}"
        number = isinstance(self.value, Real) and not isinstance(self.value, bool)
        if self.field in ("lift", "margin_lift") and number and math.isfinite(self.value):
            given += f" ({percent(self.value)})"
        allowed = self.allowed
        if isinstance(allowed, tuple):
            allowed = ", ".join(map(repr, allowed))
        lines = {**self.details, "allowed": allowed, "try": self.route, "code": self.code}
        lines = {name: text for name, text in lines.items() if text is not None}
        width = max(map(len, lines)) + 1
        why = self.reason or CODES.get(self.code, (None, "it is refused"))[1]
        told = [f"  {name + ':':{width}} {text}" for name, text in lines.items()]
        return "\n".join([f"{given}: {why}", *told])

    def __reduce__(self) -> tuple:
        """Rebuild from the fields, so the keyword-only ones survive pickle and deepcopy."""
        names = ("field", "value", "allowed", "route", "reason", "details")
        fields = {name: getattr(self, name) for name in names}
        return partial(type(self), **fields), (self.code,)


class InvalidArgument(IncrementError):
    """An argument names something absent or is not one of the options."""


class InvalidDefinition(IncrementError):
    """A definition file declares something that cannot be used."""


class InvalidData(IncrementError):
    """The data cannot be analyzed as given."""


class Unsupported(IncrementError):
    """The request is outside what incr does."""


class OutOfRange(IncrementError):
    """A declared value is outside the operating range."""


class StaleArtifact(IncrementError):
    """A saved file was written by a release with another format."""


class InternalError(Exception):
    """A broken internal invariant: a bug in incr, not in the request."""


# Every refusal, raised through `refuse`: code -> (class, what it covers).
CODES: dict[str, tuple[type[IncrementError], str]] = {
    "invalid_option": (InvalidArgument, "an option has the wrong type or is not an allowed value"),
    "missing_option": (InvalidArgument, "a keyword this call needs was not given"),
    "conflicting_option": (InvalidArgument, "an option repeats or contradicts another one"),
    "duplicate_metric_name": (InvalidArgument, "two metrics share a name"),
    "duplicate_run": (InvalidArgument, "a run of that name is already kept"),
    "unknown_run": (InvalidArgument, "the store holds no such run"),
    "unusable_statistic": (InvalidArgument, "your own statistic failed, or gave no usable answer"),
    "unknown_metric": (InvalidArgument, "a name is not one of the declared metrics"),
    "unknown_column": (InvalidArgument, "the table has no column of that name"),
    "unknown_control": (InvalidArgument, "the control is not one of the arms"),
    "invalid_definition": (InvalidDefinition, "a definition file declares something unusable"),
    "missing_values": (InvalidData, "a null, NaN or infinite value where none is allowed"),
    "not_numeric": (InvalidData, "a metric column holds something other than numbers"),
    "not_binary": (InvalidData, "a conversion or uptake column holds more than 0 and 1"),
    "duplicate_units": (InvalidData, "a unit has more rows than the table's shape allows"),
    "varying_unit": (
        InvalidData,
        "a unit's rows disagree on its arm, exposure, segment or covariate",
    ),
    "ambiguous_labels": (InvalidData, "two labels read the same as text, or one is reserved"),
    "too_few_arms": (InvalidData, "no control or no treatment arm enrolled a unit"),
    "undeclared_arm": (InvalidData, "the data holds an arm the allocation does not"),
    "control_took_up": (InvalidData, "control units took up what one_sided=True says they cannot"),
    "split_cluster": (InvalidData, "a cluster has units in more than one arm"),
    "too_few_clusters": (InvalidData, "an arm has fewer than two clusters"),
    "no_overlap": (InvalidData, "some units almost surely get, or never get, an arm"),
    "unbalanced": (InvalidData, "covariates still differ between the arms after weighting"),
    "changed_look": (InvalidData, "what an earlier look read has changed"),
    "inconsistent_log": (InvalidData, "a log of decisions contradicts itself or its own policy"),
    "too_few_units": (
        InvalidData,
        "an arm has too few units or clusters with a value, or a part of it has",
    ),
    "unusable_model": (InvalidData, "the data cannot support the model asked for"),
    "impossible_moments": (InvalidData, "sums or counts contradict each other"),
    "incomplete_family": (InvalidData, "a metric selected with others has no usable p-value"),
    "unreadable": (InvalidData, "a saved spec or result is damaged, or is something else"),
    "invalid_labels": (InvalidData, "a unit or arm of a switchback has no label of its own"),
    "invalid_steps": (InvalidData, "cycles, periods or steps are not whole numbers without a gap"),
    "invalid_schedule": (InvalidData, "a schedule has periods too many, too few or of a wrong arm"),
    "missing_assignment": (InvalidData, "a schedule's log lacks the arm of a period"),
    "unmatched_rows": (
        InvalidData,
        "rows are off their schedule or roster, repeated or of another arm",
    ),
    "invalid_times": (InvalidData, "event times are missing, no times, or all off the calendar"),
    "invalid_forecast": (InvalidData, "a forecast is not one a period, made before assignment"),
    "implausible_split": (InvalidData, "orders do not split like the probability they are said to"),
    "unsupported_schedule": (InvalidData, "a schedule cannot support the comparison"),
    "unsupported": (Unsupported, "a combination, source or feature incr does not analyze"),
    "out_of_range": (OutOfRange, "a declared number is outside its range"),
    "too_many_orders": (OutOfRange, "a cycle has more orders than one draw can address"),
    "not_representable": (OutOfRange, "a result is too large or too small to hold as a number"),
    "stale_artifact": (StaleArtifact, "a saved file has the format of another release"),
}


def percent(share: float) -> str:
    """A share of control's average as people say it: 0.05 is +5%."""
    return f"{100.0 * share:+.4g}%" if share else "0%"


def to_float(value: Real) -> float:
    """The nearest float; an infinity for a number past them all."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def plain(value: object) -> object:
    """The value as data that can be pickled and printed; anything else as its type, `<Type>`."""
    if isinstance(value, Rational) and max(abs(value.numerator), value.denominator) > LARGEST:
        return to_float(value)  # Python may refuse to print so many digits
    if value is None or isinstance(value, Number | str | date | timedelta):
        return value
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return tuple(map(plain, value))
    return hidden(value)


def hidden(value: object) -> str:
    """A value that must not be printed, such as a unit's id, as its type: `<str>`."""
    return f"<{type(value).__name__}>"


def listed(names: Iterable[str], what: str = "labels") -> str:
    """Names for a message; only how many there are, where a column may hold more than arms."""
    names = tuple(names)
    return ", ".join(names) if len(names) <= SHOWN else f"{len(names)} {what}"


def one_of(field: str, values: Iterable[object]) -> str:
    """The route that picks one of the values there are: `field=<one of 'a', 'b'>`."""
    return f"{field}=<one of {listed(repr(one) for one in values if one is not None)}>"


def _shown(value: object) -> object:
    """A single value as it is, or a short tuple of numbers or text; anything that holds more,
    perhaps a column's, as its type."""
    if (
        isinstance(value, tuple)
        and len(value) <= SHOWN
        and all(isinstance(one, Real | str) for one in value)
    ):
        return plain(value)
    return hidden(value) if isinstance(value, Mapping | list | tuple) else plain(value)


def refuse(
    code: str,
    *,
    field: str,
    value: object,
    route: str,
    allowed: object = None,
    reason: str | None = None,
    details: Mapping[str, object] | None = None,
) -> NoReturn:
    """Raise the class of a code of `CODES`, with `route`, the way that works.

    For what a user declares (a spec, a metric, a design) a route reads as the change to make:
    keywords for the same call, or `without <name>=`. Alternatives are joined by " or "; `<...>`
    is for the user to fill in, and `...` inside a call is what it already held. Elsewhere it says
    in the user's words what to change. Why goes into `reason`. A refused id is passed as `hidden`.
    """
    named = None if details is None else {name: plain(item) for name, item in details.items()}
    raise CODES[code][0](
        code,
        field=field,
        value=_shown(value),
        allowed=plain(allowed),
        route=route,
        reason=reason,
        details=named,
    )


def keep(declaration: object, **checked: object) -> None:
    """Store checked values on a frozen declaration."""
    for name, value in checked.items():
        object.__setattr__(declaration, name, value)


def check_choice(field: str, value: object, allowed: Sequence[str]) -> None:
    """Refuse a value that is not one of the words allowed."""
    if not isinstance(value, str) or value not in allowed:
        value = value if isinstance(value, str) else hidden(value)
        refuse(
            "invalid_option",
            field=field,
            value=value,
            allowed=allowed,
            route=one_of(field, allowed),
        )


def check_text(field: str, value: object, what: str = "a column's name") -> None:
    """Refuse anything but text that is not blank."""
    if not isinstance(value, str) or not value.strip():
        route = f"{field}='<{what}>'"
        value = value if isinstance(value, str) else hidden(value)
        refuse("invalid_option", field=field, value=value, allowed=f"{what}, as text", route=route)


def check_number(
    field: str, value: object, *, above: float = -math.inf, route: str | None = None
) -> float:
    """The value as a float; anything but a finite number greater than `above` is refused."""
    allowed = "a finite number" if above == -math.inf else f"a finite number above {above:g}"
    route = route or f"{field}=<{allowed}>"
    if isinstance(value, bool) or not isinstance(value, Real):
        refuse("invalid_option", field=field, value=value, allowed=allowed, route=route)
    found = to_float(value)
    if not (math.isfinite(found) and found > above):
        refuse("out_of_range", field=field, value=value, allowed=allowed, route=route)
    return found


def check_fraction(field: str, value: object, example: float) -> float:
    """The value as a float; anything but a number strictly between 0 and 1 is refused."""
    allowed, route = "a number strictly between 0 and 1", f"{field}={example}"
    if isinstance(value, bool) or not isinstance(value, Real):
        refuse("invalid_option", field=field, value=value, allowed=allowed, route=route)
    found = to_float(value)
    if not 0 < found < 1:
        refuse("out_of_range", field=field, value=value, allowed=allowed, route=route)
    return found


def check_count(field: str, value: object, least: int = 1) -> int:
    """The value as an int; anything but a whole number of at least `least` is refused."""
    allowed, route = f"a whole number of at least {least}", f"{field}={max(least, 1)}"
    if isinstance(value, bool) or not isinstance(value, Integral):
        refuse("invalid_option", field=field, value=value, allowed=allowed, route=route)
    if value < least:
        refuse("out_of_range", field=field, value=value, allowed=allowed, route=route)
    return int(value)


def check_instant(field: str, value: object) -> datetime:
    """A day, or a moment, as a moment with its zone; anything else is refused."""
    try:
        moment = datetime.fromisoformat(value) if isinstance(value, str) else value
    except ValueError:
        moment = None
    if isinstance(moment, date) and not isinstance(moment, datetime):
        moment = datetime.combine(moment, time())
    if not isinstance(moment, datetime):
        refuse("invalid_option", field=field, value=value, route=f"{field}='2025-03-01'")
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def check_alpha(alpha: object) -> float:
    """The level as a float; anything but a number strictly between 0 and 1 is refused."""
    return check_fraction("alpha", alpha, 0.05)


def renamed[C: type](kept: C) -> C:
    """A dataclass whose name 0.1 had too: a keyword that 0.1 alone took is told the one of now."""
    made = kept.__init__

    @wraps(made)
    def init(self: object, *args: object, **given: object) -> None:
        if not given.keys() <= kept.__dataclass_fields__.keys():
            from increment._moved import refuse_keywords

            refuse_keywords(kept.__name__, given)
        made(self, *args, **given)

    kept.__init__ = init
    return kept


def removed(module: str) -> Callable[[str], NoReturn]:
    """The `__getattr__` of a module that 0.1 had too: it says what took the place of a name."""

    def missing(name: str) -> NoReturn:
        if not name.startswith("_"):  # Python itself asks for such names, at every import
            from increment._moved import told

            if text := told(f"{module}.{name}"):
                raise AttributeError(text)
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    # `from ... import` hides the text of an AttributeError. In a module with a path Python then looks
    # for a module of that name, and `_Removed` in `increment/__init__.py` answers with the same text.
    if module in sys.modules:
        vars(sys.modules[module]).setdefault("__path__", [])
    return missing


if not TYPE_CHECKING:
    __getattr__ = removed(__name__)
