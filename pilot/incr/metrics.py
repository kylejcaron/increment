"""Metrics: what to measure on each unit, the columns that hold it and how it is judged."""

from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, dataclass, replace
from typing import NoReturn

from incr.errors import (
    check_choice,
    check_count,
    check_fraction,
    check_number,
    check_text,
    refuse,
)

ROLES = ("primary", "guardrail", "secondary")
BETTER = ("higher", "lower")
MISSING = ("refuse", "zero", "skip")
COVARIATE_MISSING = ("refuse", "zero", "mean")

_ALL = ("name", "missing")
_PLAN = ("role", "better")
_MARGINS = ("margin_lift", "margin_diff")
_ADJUSTED = ("covariate", "covariate_missing", "prior")
# The options each function takes; any other known option is refused with a way to do without it.
OPTIONS = {
    "mean": (*_ALL, *_PLAN, *_MARGINS, *_ADJUSTED, "days", "cap", "floor"),
    "ratio": (*_ALL, *_PLAN, *_MARGINS, *_ADJUSTED, "days"),
    "conversion": (*_ALL, *_PLAN, *_MARGINS, *_ADJUSTED, "days", "method"),
    "retention": (*_ALL, *_PLAN, *_MARGINS, *_ADJUSTED, "method"),
    "quantile": (*_ALL, *_PLAN),
    "custom": (*_ALL, "days"),
}


@dataclass(frozen=True, slots=True)
class Metric:
    """One declared metric, as `mean`, `ratio`, `conversion`, `retention`, `quantile` and `custom`
    make it. An option that does not apply to the kind keeps its default.
    """

    name: str
    kind: str  # "mean", "ratio", "conversion" (retention too), "quantile" or "custom"
    columns: tuple[str, ...]  # the outcome, a ratio's denominator, then the covariates
    adjusted: bool = False  # whether `columns` ends in covariates
    _: KW_ONLY
    role: str | None = None  # one of ROLES; None: reported, decides nothing
    better: str | None = None  # one of BETTER; None: undirected
    margin_lift: float | None = None  # a guardrail's tolerated loss, a fraction of control's value
    margin_diff: float | None = None  # the same in the metric's units; a guardrail has one of them
    missing: str = "refuse"  # what a missing outcome means: one of MISSING
    covariate_missing: str = "refuse"  # what a missing covariate means: one of COVARIATE_MISSING
    days: int | None = None  # days of outcome counted, the exposure day first; None: all
    cap: float | None = None  # values above are cut to it, after `missing`; mean only
    floor: float | None = None  # values below are raised to it; mean only
    method: str | None = None  # "exact": always the finite-sample test; conversion only
    prior: object = None  # a unit's value with a `kind`, on the lift
    band: tuple[int, int | None] | None = (
        None  # retention: first day, and first day after (None: ever)
    )
    q: float | None = None  # quantile only: which one, strictly between 0 and 1
    fn: Callable | None = None  # custom only: fn(treatment, control) -> {"estimate": ..., ...}

    @property
    def outcome(self) -> str:
        """The outcome column."""
        return self.columns[0]

    @property
    def denominator(self) -> str | None:
        """A ratio's denominator column, else None."""
        return self.columns[1] if self.kind == "ratio" else None

    @property
    def covariates(self) -> tuple[str, ...]:
        """The covariate columns, in the order declared."""
        return self.columns[2 if self.kind == "ratio" else 1 :] if self.adjusted else ()


def mean(  # noqa: PLR0913
    column: str,
    *,
    covariate: str | Sequence[str] | None = None,
    name: str | None = None,
    role: str | None = None,
    better: str | None = None,
    margin_lift: float | None = None,
    margin_diff: float | None = None,
    missing: str = "refuse",
    covariate_missing: str = "refuse",
    cap: float | None = None,
    floor: float | None = None,
    prior: object = None,
    days: int | None = None,
    **others: object,
) -> Metric:
    """The mean of a column per unit."""
    return _metric("mean", (column,), locals())


def ratio(
    numerator: str,
    denominator: str,
    *,
    covariate: str | Sequence[str] | None = None,
    name: str | None = None,
    role: str | None = None,
    better: str | None = None,
    margin_lift: float | None = None,
    margin_diff: float | None = None,
    missing: str = "refuse",
    covariate_missing: str = "refuse",
    prior: object = None,
    days: int | None = None,
    **others: object,
) -> Metric:
    """The mean of the numerator over the mean of the denominator."""
    return _metric("ratio", (numerator, denominator), locals())


def conversion(
    column: str,
    *,
    covariate: str | Sequence[str] | None = None,
    name: str | None = None,
    role: str | None = None,
    better: str | None = None,
    margin_lift: float | None = None,
    margin_diff: float | None = None,
    missing: str = "refuse",
    covariate_missing: str = "refuse",
    method: str | None = None,
    prior: object = None,
    days: int | None = None,
    **others: object,
) -> Metric:
    """The share of units for which a boolean or 0/1 column is true."""
    return _metric("conversion", (column,), locals())


def retention(
    column: str,
    band: int | tuple[int, int],
    *,
    covariate: str | Sequence[str] | None = None,
    name: str | None = None,
    role: str | None = None,
    better: str | None = None,
    margin_lift: float | None = None,
    margin_diff: float | None = None,
    missing: str = "refuse",
    covariate_missing: str = "refuse",
    method: str | None = None,
    prior: object = None,
    **others: object,
) -> Metric:
    """The share of units active in a band of days after exposure, the exposure day being 0.

    `band=(7, 14)` is days 7 to 13; `band=7` is day 7 or any later one.
    """
    return _metric("retention", (column,), locals())


def quantile(
    column: str,
    q: float,
    *,
    name: str | None = None,
    role: str | None = None,
    better: str | None = None,
    missing: str = "refuse",
    **others: object,
) -> Metric:
    """A quantile of a column over units, such as the 0.9 quantile of latency."""
    return _metric("quantile", (column,), locals())


def custom(
    column: str,
    fn: Callable,
    *,
    name: str | None = None,
    missing: str = "refuse",
    days: int | None = None,
    **others: object,
) -> Metric:
    """A statistic of your own: `fn(treatment, control)` gets each arm's values as an array."""
    return _metric("custom", (column,), locals())


def _metric(made_by: str, columns: tuple[str, ...], given: dict[str, object]) -> Metric:
    """The checked metric of one of the functions above, from the options it was given."""
    options = {name: given[name] for name in OPTIONS[made_by]}
    options |= {name: given[name] for name in ("band", "q", "fn") if name in given}
    for option, value in given["others"].items():
        _refuse_option(made_by, columns[0], option, value)
    covariate, name = options.pop("covariate", None), options.pop("name")
    if covariate is None or isinstance(covariate, str):
        covariate = () if covariate is None else (covariate,)
    elif isinstance(covariate, list | tuple) and covariate:
        covariate = tuple(covariate)
    else:
        route = "covariate='<column>', or a list of columns"
        refuse("invalid_option", field="covariate", value=covariate, route=route)
    if name is None:
        name = "/".join(map(str, columns))
    kind = "conversion" if made_by == "retention" else made_by
    if made_by == "retention" and not isinstance(options["band"], list | tuple):
        options["band"] = (options["band"], None)
    return checked(Metric(name, kind, (*columns, *covariate), bool(covariate), **options))


def checked(metric: Metric) -> Metric:
    """The metric with plain numbers, once every rule that needs only the metric holds."""
    fields = ("numerator", "denominator") if metric.kind == "ratio" else ("column",)
    fields += ("covariate",) * len(metric.covariates)
    for field, column in zip(fields, metric.columns, strict=True):
        check_text(field, column)
    check_text("name", metric.name, "the metric's name")
    if len(set(metric.covariates)) < len(metric.covariates):
        route = f"covariate={list(dict.fromkeys(metric.covariates))}"
        refuse("invalid_option", field="covariate", value=metric.covariates, route=route)
    check_choice("missing", metric.missing, MISSING)
    check_choice("covariate_missing", metric.covariate_missing, COVARIATE_MISSING)
    if metric.covariate_missing != "refuse" and not metric.adjusted:
        _conflict("covariate_missing", metric.covariate_missing, "covariate='<column>' beside it")
    numbers = _check_limits(metric) | _check_kind(metric) | _check_role(metric)
    return replace(metric, **numbers)


def _check_limits(metric: Metric) -> dict[str, object]:
    """The limits and the window as plain numbers, refused unless in order and in whole days."""
    found: dict[str, object] = {}
    for field in ("cap", "floor"):
        if getattr(metric, field) is not None:
            found[field] = check_number(field, getattr(metric, field))
    if len(found) == 2 and metric.floor >= metric.cap:
        route = f"floor=<a number below {metric.cap}>"
        refuse(
            "conflicting_option",
            field="floor",
            value=metric.floor,
            route=route,
            reason="the floor must lie below the cap",
            details={"cap": metric.cap},
        )
    if metric.days is not None:
        found["days"] = check_count("days", metric.days)
    if metric.band is not None:
        first, after = metric.band if len(metric.band) == 2 else (None, None)
        first = check_count("band", first, least=0)
        after = None if after is None else check_count("band", after, least=0)
        if after is not None and after <= first:
            route = f"band=({first}, {first + 1}), the second day being the first left out"
            refuse("invalid_option", field="band", value=metric.band, route=route)
        found["band"] = (first, after)
    return found


def _check_kind(metric: Metric) -> dict[str, object]:
    """A kind's own option, refused when missing, unusable or at odds with a covariate."""
    if metric.kind == "quantile":
        if metric.role == "guardrail":
            _refuse_option("quantile", metric.outcome, "role", metric.role)
        return {"q": check_fraction("q", metric.q, 0.9)}
    if metric.kind == "custom" and not callable(metric.fn):
        route = "fn=<a function of (treatment, control)>"
        refuse("invalid_option", field="fn", value=metric.fn, route=route)
    if metric.method is not None:
        check_choice("method", metric.method, ("exact",))
        if metric.adjusted:
            route = f"incr.conversion({metric.outcome!r}, method='exact') without covariate="
            reason, value = "the finite-sample test takes no covariate", metric.covariates
            refuse("unsupported", field="covariate", value=value, route=route, reason=reason)
    if metric.prior is not None and not isinstance(getattr(metric.prior, "kind", None), str):
        route = "prior=incr.bayes.Normal(<mean>, <sd>)"
        refuse("invalid_option", field="prior", value=metric.prior, route=route)
    return {}


def _check_role(metric: Metric) -> dict[str, object]:
    """The margin as a number; a role without what it needs, or a margin without one, is refused."""
    if metric.role is not None:
        check_choice("role", metric.role, ROLES)
    if metric.better is not None:
        check_choice("better", metric.better, BETTER)
    margins = {
        name: check_number(name, getattr(metric, name), above=0.0)
        for name in _MARGINS
        if getattr(metric, name) is not None
    }
    if metric.role != "guardrail":
        if margins:
            name, value = next(iter(margins.items()))
            _conflict(name, value, "role='guardrail' beside it")
        return {}
    if metric.better is None:
        route = "better='higher' or better='lower': the side that is good"
        refuse("missing_option", field="better", value=None, allowed=BETTER, route=route)
    if not margins:
        route = "margin_lift=<a fraction of control's value> or margin_diff=<in the metric's units>"
        refuse("missing_option", field="margin_lift", value=None, route=route)
    if len(margins) == 2:
        _conflict("margin_lift", metric.margin_lift, "margin_lift= or margin_diff=, not both")
    if metric.better == "higher" and (metric.margin_lift or 0.0) >= 1.0:
        route = "margin_lift=<a number below 1>, or margin_diff= in the metric's units"
        reason = "a loss of all of control's value or more cannot be tested as a lift"
        value = metric.margin_lift
        refuse("out_of_range", field="margin_lift", value=value, route=route, reason=reason)
    return margins


def _conflict(field: str, value: object, route: str) -> NoReturn:
    refuse("conflicting_option", field=field, value=value, route=route)


def _refuse_option(made_by: str, column: object, option: str, value: object) -> NoReturn:
    """Refuse an option its function does not take: one of another kind, or no option at all."""
    allowed = OPTIONS[made_by]
    if not any(option in options for options in OPTIONS.values()):
        route = f"incr.{made_by}(...) with one of {', '.join(allowed)}"
        refuse("invalid_option", field=option, value=value, allowed=allowed, route=route)
    call = f"incr.{made_by}({column!r}, ...)"
    route = f"{call} without {option}="
    if made_by == "quantile" and option in ("role", *_MARGINS):
        route = (
            f"incr.conversion(<a 0/1 column: {column} over your limit>, role='guardrail', "
            f"better='lower', margin_diff=...), and {call} with no role to report the quantile"
        )
    elif made_by == "ratio" and option in ("cap", "floor"):
        route = f"{call} on a numerator column that is already limited"
    elif made_by == "custom":
        route = f"{call} without {option}=, doing the same inside fn"
    refuse("unsupported", field=option, value=value, allowed=allowed, route=route)
