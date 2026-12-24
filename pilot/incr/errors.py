"""Refusals, the operating range, and the argument checks shared by estimation and planning."""

from functools import partial
from numbers import Real

ALTERNATIVES = ("two-sided", "greater", "less")
MAX_UNITS = 10**9
SMALLEST, LARGEST = 1e-30, 1e30


class IncrError(Exception):
    """A refused request: a stable code, the field and value at fault, and the call that works."""

    def __init__(
        self,
        code: str,
        *,
        field: str,
        value: object,
        allowed: object = None,
        route: str | None = None,
        reason: str | None = None,
    ) -> None:
        self.code, self.field, self.value = code, field, value
        self.allowed, self.route, self.reason = allowed, route, reason
        notes = (f"allowed: {allowed}" if allowed is not None else None, reason, route)
        super().__init__("; ".join([f"{code}: {field}={value!r}", *filter(None, notes)]))

    def __reduce__(self) -> tuple:
        """Rebuild from the fields, so the keyword-only ones survive pickle and deepcopy."""
        fields = {
            name: getattr(self, name) for name in ("field", "value", "allowed", "route", "reason")
        }
        return partial(type(self), **fields), (self.code,)


class InvalidArgument(IncrError):
    """An argument names something absent or is not one of the options."""


class InvalidData(IncrError):
    """The data cannot be analyzed as given."""


class Unsupported(IncrError):
    """The request is outside what incr does."""


class OutOfRange(IncrError):
    """A declared value is outside the operating range."""


class InternalError(Exception):
    """A broken internal invariant: a bug in incr, not in the request."""


def check_alpha(alpha: float) -> None:
    """Refuse a significance level that is not a number in the operating range."""
    if not isinstance(alpha, Real):
        route = "pass alpha as a number, such as 0.05"
        raise InvalidArgument("invalid_option", field="alpha", value=alpha, route=route)
    if not 1e-6 <= alpha <= 0.5:
        allowed = "1e-6 <= alpha <= 0.5"
        raise OutOfRange(
            "out_of_range", field="alpha", value=alpha, allowed=allowed, route=f"pass {allowed}"
        )


def check_alternative(alternative: str) -> None:
    """Refuse an alternative that is not one of the three options."""
    if alternative not in ALTERNATIVES:
        route = f"pass alternative as one of {', '.join(ALTERNATIVES)}"
        raise InvalidArgument(
            "invalid_option",
            field="alternative",
            value=alternative,
            allowed=ALTERNATIVES,
            route=route,
        )
