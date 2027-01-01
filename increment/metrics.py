"""Metrics: what to measure on each unit, the columns that hold it and how it is judged."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, fields, replace
from inspect import signature
from numbers import Integral
from typing import TYPE_CHECKING, Never, NoReturn, Protocol, cast

from increment.errors import (
    check_choice,
    check_count,
    check_fraction,
    check_number,
    check_text,
    refuse,
    renamed,
)

if TYPE_CHECKING:  # only named here, so that `import increment` needs no NumPy
    import numpy as np

    from increment.cells import Note
    from increment.moments import Moments

ROLES = ("primary", "guardrail", "secondary")
BETTER = ("higher", "lower")
MISSING = ("refuse", "zero", "skip")
COVARIATE_MISSING = ("refuse", "zero", "mean", "indicator")
TAKES = ("arms", "units")  # of a custom statistic: two arms' values, or every unit of all arms

_MARGINS = ("margin_lift", "margin_diff")
MOST_LIFT = 1e6  # no lift beyond this is tested against or planned for


class Kinded(Protocol):
    """A design, or a unit's value such as a prior: it says the word it is served by."""

    @property
    def kind(self) -> str: ...


class Indexed(Kinded, Protocol):
    """A surrogate index: the columns it is made of, and which of them are from before exposure."""

    @property
    def outcome(self) -> str: ...

    @property
    def columns(self) -> tuple[str, ...]: ...

    @property
    def covariate(self) -> tuple[str, ...]: ...

    def values(self, columns: "Mapping[str, np.ndarray]") -> "np.ndarray": ...

    def weighted_pair(
        self, pair: "tuple[Moments, Moments]", covariate: str | None
    ) -> "tuple[Moments, Moments]": ...

    def weights_variance(
        self, pair: "tuple[Moments, Moments]", covariate: str | None
    ) -> tuple[float, float, float]: ...

    def furthest(self, control: "Moments | None") -> tuple[str | None, float | None]: ...

    def notes(self, metric: str) -> "list[Note]": ...


@renamed
@dataclass(frozen=True, slots=True)
class Metric:
    """One declared metric, as `mean`, `ratio`, `conversion`, `retention`, `quantile`, `custom` and
    `long_term` make it. An option that does not apply to the kind keeps its default.
    """

    name: str
    kind: str  # "mean", "ratio", "conversion" (retention too), "quantile", "custom" or "long_term"
    columns: tuple[str, ...]  # what is measured (outcome, denominator or inputs), then covariates
    _: KW_ONLY
    role: str | None = None  # one of ROLES; None: reported, decides nothing
    better: str | None = None  # one of BETTER; None: undirected
    # The loss tolerated: a fraction of control's value, or in the metric's units. At most one, and
    # `better` with it; a guardrail has one. The metric is then tested for being no worse than that.
    margin_lift: float | None = None
    margin_diff: float | None = None
    missing: str = "refuse"  # what a missing outcome means: one of MISSING
    covariate_missing: str = "refuse"  # what a missing covariate means: one of COVARIATE_MISSING
    days: int | None = None  # days of outcome counted, the exposure day first; None: all
    cap: float | None = None  # values above are cut to it, after `missing`; mean only
    floor: float | None = None  # values below are raised to it; mean only
    method: str | None = None  # "exact": always the finite-sample test; conversion only
    prior: Kinded | None = None  # a unit's value with a `kind`, on the scale its `on` names
    # The first day counted and the first left out (None: ever); on a conversion, it is retention.
    band: tuple[int, int | None] | None = None
    q: float | None = None  # quantile only: which one, strictly between 0 and 1
    fn: Callable | None = None  # custom only
    takes: str = "arms"  # custom only: what `fn` is given, one of TAKES
    index: Indexed | None = None  # long_term only
    # The author's words on what it measures, shown beside it; no number depends on them.
    description: str | None = field(default=None, compare=False)

    def __repr__(self) -> str:
        """The call that makes it."""
        call = as_call(self)
        if len(self.covariates) == 1:
            call["covariate"] = self.covariates[0]
        if self.band is not None and self.band[1] is None:
            call["band"] = self.band[0]
        index = self.index
        if self.name == ("/".join(self.measured) if index is None else _predicted(index)):
            del call["name"]
        kind, shown = call.pop("kind"), {"fn": getattr(self.fn, "__name__", self.fn)}
        if index is None:
            said = [repr(column) for column in self.measured]
        else:
            said = [_named(index)]
            del call["index"]
        said += [
            f"{name}={shown[name] if name in shown else repr(value)}"
            for name, value in call.items()
            if name not in ("column", "numerator", "denominator")
        ]
        return f"incr.{kind}({', '.join(said)})"

    @property
    def outcome(self) -> str:
        """The outcome column."""
        return self.columns[0]

    @property
    def denominator(self) -> str | None:
        """A ratio's denominator column, else None."""
        return self.columns[1] if self.kind == "ratio" else None

    @property
    def measured(self) -> tuple[str, ...]:
        """The outcome, and a ratio's denominator, or an index's inputs: what is no covariate."""
        if self.index is not None:
            return self.columns[: len(self.index.columns)]
        return self.columns[: 2 if self.kind == "ratio" else 1]

    @property
    def before(self) -> tuple[str, ...]:
        """The measured columns that are from before exposure: an index's own covariates."""
        return () if self.index is None else self.index.covariate

    @property
    def covariates(self) -> tuple[str, ...]:
        """The covariate columns, in the order declared."""
        return self.columns[len(self.measured) :]

    @property
    def adjusted(self) -> bool:
        """Whether it has a covariate."""
        return bool(self.covariates)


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
    prior: Kinded | None = None,
    days: int | None = None,
    band: int | tuple[int, int] | None = None,
    description: str | None = None,
    **others: Never,
) -> Metric:
    """The mean of a column per unit.

    `days=7` counts each unit's first 7 days, the day of entry being 0; `band=(21, 28)` days 21 to
    27, and `band=21` day 21 and every later one.

    `role=`, `better=` and a margin (`margin_lift=`, `margin_diff=`) make it decide: see
    "Can we ship it?" on the API page.
    """
    return _metric(
        "mean",
        (column,),
        others,
        covariate=covariate,
        name=name,
        role=role,
        better=better,
        margin_lift=margin_lift,
        margin_diff=margin_diff,
        missing=missing,
        covariate_missing=covariate_missing,
        cap=cap,
        floor=floor,
        prior=prior,
        days=days,
        band=band,
        description=description,
    )


def ratio(  # noqa: PLR0913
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
    prior: Kinded | None = None,
    days: int | None = None,
    band: int | tuple[int, int] | None = None,
    description: str | None = None,
    **others: Never,
) -> Metric:
    """The mean of the numerator over the mean of the denominator.

    `role=`, `better=` and a margin (`margin_lift=`, `margin_diff=`) make it decide: see
    "Can we ship it?" on the API page.
    """
    return _metric(
        "ratio",
        (numerator, denominator),
        others,
        covariate=covariate,
        name=name,
        role=role,
        better=better,
        margin_lift=margin_lift,
        margin_diff=margin_diff,
        missing=missing,
        covariate_missing=covariate_missing,
        prior=prior,
        days=days,
        band=band,
        description=description,
    )


def conversion(  # noqa: PLR0913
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
    prior: Kinded | None = None,
    days: int | None = None,
    description: str | None = None,
    **others: Never,
) -> Metric:
    """The share of units for which a boolean or 0/1 column is true.

    `role=`, `better=` and a margin (`margin_lift=`, `margin_diff=`) make it decide: see
    "Can we ship it?" on the API page.
    """
    return _metric(
        "conversion",
        (column,),
        others,
        covariate=covariate,
        name=name,
        role=role,
        better=better,
        margin_lift=margin_lift,
        margin_diff=margin_diff,
        missing=missing,
        covariate_missing=covariate_missing,
        method=method,
        prior=prior,
        days=days,
        description=description,
    )


def retention(  # noqa: PLR0913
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
    prior: Kinded | None = None,
    description: str | None = None,
    **others: Never,
) -> Metric:
    """The share of units active in a band of days after exposure, the exposure day being 0.

    `role=`, `better=` and a margin (`margin_lift=`, `margin_diff=`) make it decide: see
    "Can we ship it?" on the API page.

    `band=(7, 14)` is days 7 to 13; `band=7` is day 7 or any later one.
    """
    return _metric(
        "retention",
        (column,),
        others,
        band=band,
        covariate=covariate,
        name=name,
        role=role,
        better=better,
        margin_lift=margin_lift,
        margin_diff=margin_diff,
        missing=missing,
        covariate_missing=covariate_missing,
        method=method,
        prior=prior,
        description=description,
    )


def quantile(
    column: str,
    q: float,
    *,
    name: str | None = None,
    role: str | None = None,
    better: str | None = None,
    missing: str = "refuse",
    prior: Kinded | None = None,
    description: str | None = None,
    **others: Never,
) -> Metric:
    """A quantile of a column over units, such as the 0.9 quantile of latency.

    `role="primary"` and `better=` make it decide; it takes no margin, so it cannot be a guardrail:
    see "Can we ship it?" on the API page.
    """
    return _metric(
        "quantile",
        (column,),
        others,
        q=q,
        name=name,
        role=role,
        better=better,
        missing=missing,
        prior=prior,
        description=description,
    )


def custom(
    column: str,
    fn: Callable,
    *,
    name: str | None = None,
    takes: str = "arms",
    missing: str = "refuse",
    days: int | None = None,
    band: int | tuple[int, int] | None = None,
    description: str | None = None,
    **others: Never,
) -> Metric:
    """A statistic of your own, shown as it is given.

    `fn(treatment, control)` gets two arms' values as arrays and returns a mapping of any of
    `estimate`, `p_value`, `lower` and `upper` with `confidence`, `control` and `treatment` (what
    it is in each arm), and `reason`. With `takes="units"`, `fn(units, control)` gets the arrays
    "unit", "arm" and "value" of all arms, and returns such a mapping for each treatment arm.
    """
    return _metric(
        "custom",
        (column,),
        others,
        fn=fn,
        takes=takes,
        name=name,
        missing=missing,
        days=days,
        band=band,
        description=description,
    )


def long_term(
    index: Indexed,
    *,
    name: str | None = None,
    covariate: str | None = None,
    missing: str = "refuse",
    days: int | None = None,
    role: str | None = None,
    better: str | None = None,
    margin_lift: float | None = None,
    margin_diff: float | None = None,
    description: str | None = None,
    **others: Never,
) -> Metric:
    """What an outcome is expected to be in the long term, by a surrogate index of short-term
    columns. `days` is the short window, for a table by user and day. Without a `role` the row is
    reported and decides nothing.
    """
    if not has_kind(index) or index.kind != "index":
        route = "index=incr.surrogate.fit(...) or index=incr.surrogate.scored(...)"
        refuse("invalid_option", field="index", value=index, route=route)
    # The index's own covariate, given here too, takes `missing`'s meaning, zero included.
    one = covariate
    if isinstance(covariate, list | tuple) and len(covariate) == 1:  # as `as_call` writes it
        one = covariate[0]
    filled = missing == "zero" and one in index.covariate
    return _metric(
        "long_term",
        index.columns,
        others,
        index=index,
        name=_predicted(index) if name is None else name,
        covariate=covariate,
        missing=missing,
        covariate_missing="zero" if filled else "refuse",
        days=days,
        role=role,
        better=better,
        margin_lift=margin_lift,
        margin_diff=margin_diff,
        description=description,
    )


def funnel(
    *steps: str,
    role: str | None = None,
    better: str | None = None,
    margin_lift: float | None = None,
    margin_diff: float | None = None,
    covariate: str | Sequence[str] | None = None,
    covariate_missing: str = "refuse",
    method: str | None = None,
    prior: Kinded | None = None,
    missing: str = "refuse",
    **others: Never,
) -> tuple[Metric, ...]:
    """The share of units that reached each step, and the rate from each step to the next.

    The steps are measures named in the order they happen, as `after=` makes them. `role=`,
    the margins, `method=` and `prior=` go to the last share only.
    """
    if others:
        option, value = next(iter(others.items()))
        route = f"{option}= on each measure" if option == "days" else f"without {option}="
        reason = "incr.funnel does not take it"
        refuse("invalid_option", field=option, value=value, route=route, reason=reason)
    if len(steps) < 2:
        route = "incr.funnel('<first step>', '<second step>', ...)"
        reason = "a funnel has two steps or more"
        refuse("invalid_option", field="steps", value=len(steps), route=route, reason=reason)
    for name in steps:
        check_text("column", name)
    repeated = [name for name in steps if steps.count(name) > 1]
    if repeated:
        route = "each step once, in the order of their after="
        refuse("invalid_option", field="steps", value=repeated[0], route=route)
    *before, last = steps
    shares = [
        conversion(
            name,
            covariate=covariate,
            better=better,
            missing=missing,
            covariate_missing=covariate_missing,
        )
        for name in before
    ]
    shares.append(
        conversion(
            last,
            covariate=covariate,
            better=better,
            missing=missing,
            covariate_missing=covariate_missing,
            role=role,
            margin_lift=margin_lift,
            margin_diff=margin_diff,
            method=method,
            prior=prior,
        )
    )
    rates = [
        ratio(
            later,
            earlier,
            covariate=covariate,
            better=better,
            missing=missing,
            covariate_missing=covariate_missing,
        )
        for earlier, later in zip(steps, steps[1:], strict=False)
    ]
    return (*shares, *rates)


def _predicted(index: Indexed) -> str:
    """What the long-term metric is called unless it is given a name."""
    return f"{index.outcome} (predicted)"


def _named(index: Indexed) -> str:
    """How a call shows an index, which is too long to print."""
    return f"<the index of {index.outcome!r}>"


def _metric(
    made_by: str,
    columns: tuple[str, ...],
    others: dict[str, object],
    *,
    name: str | None,
    covariate: object = None,
    **options: object,
) -> Metric:
    """The checked metric of one of the functions above; `others` are options it does not take."""
    own = ("numerator", "denominator") if made_by == "ratio" else ("column",)
    if made_by != "long_term":  # an index has checked its own columns
        for which, column in zip(own, columns, strict=True):
            check_text(which, column)
    for option, value in others.items():
        _refuse_option(made_by, columns[0], option, value)
    if covariate is None or isinstance(covariate, str):
        covariate = () if covariate is None else (covariate,)
    elif isinstance(covariate, list | tuple) and covariate:
        covariate = tuple(covariate)
    else:
        route = "covariate='<column>' or covariate=['<column>'] or without covariate="
        refuse("invalid_option", field="covariate", value=covariate, route=route)
    if name is None:
        name = "/".join(columns)
    band = options.get("band")
    if (band is not None or made_by == "retention") and not isinstance(band, list | tuple):
        options["band"] = (band, None)
    kind = "conversion" if made_by == "retention" else made_by
    metric = Metric(name, kind, (*columns, *covariate), **options)
    _check_words(metric)
    numbers = _check_limits(metric) | _check_kind(metric) | _check_role(metric)
    return replace(metric, **numbers)


# The function behind each kind; retention is a conversion with a band.
KINDS = {
    one.__name__: one for one in (mean, ratio, conversion, retention, quantile, custom, long_term)
}


def made_by(metric: Metric) -> str:
    """The name of the function that makes the metric."""
    return "retention" if metric.kind == "conversion" and metric.band is not None else metric.kind


def as_call(metric: Metric) -> dict[str, object]:
    """The metric as the function that makes it, under `kind`, and the keywords to give it."""
    own = ("numerator", "denominator") if metric.kind == "ratio" else ("column",)
    own = () if metric.index is not None else own  # the index names its columns itself
    found = {"kind": made_by(metric)}
    found |= dict(zip(own, metric.columns, strict=False)) | {"name": metric.name}
    if metric.adjusted:
        found["covariate"] = list(metric.covariates)
    options = [one for one in fields(metric) if one.kw_only]
    if metric.index is not None:  # `long_term` sets it itself
        options = [one for one in options if one.name != "covariate_missing"]
    held = {one.name: getattr(metric, one.name) for one in options}
    return found | {one.name: held[one.name] for one in options if held[one.name] != one.default}


def from_call(call: Mapping[str, object]) -> Metric:
    """The metric `as_call` described, made and checked by the same function."""
    given = dict(call)
    kind = given.pop("kind")
    check_choice("kind", kind, tuple(KINDS))
    return KINDS[kind](**given)


def written(metric: Metric, change: str = "", *, other: str | None = None) -> str:
    """The metric's call for a route, with a change to it and a column to replace by another."""
    if metric.index is not None:
        return _written_index(metric, change, other)
    columns = metric.measured
    own = ["'<another column>'" if column == other else repr(column) for column in columns]
    return f"incr.{made_by(metric)}({', '.join([*own, '...', *filter(None, [change])])})"


def _written_index(metric: Metric, change: str, other: str | None) -> str:
    """`written` for a long-term metric, which takes an index and no `covariate_missing=`."""
    index = cast(Indexed, metric.index)
    own = _named(index)
    if other in metric.measured:
        own = f"<an index of {index.outcome!r} without {other!r}>"
    if change == "covariate_missing='indicator'":
        return f"incr.long_term({own}) without covariate="
    fills = {"covariate_missing='mean'": "its mean", "covariate_missing='zero'": "0"}
    if change in fills:  # the data is filled instead
        change = f"covariate=<{metric.covariates[0]!r} with {fills[change]} in each gap>"
    return f"incr.long_term({', '.join([own, '...', *filter(None, [change])])})"


def _check_words(metric: Metric) -> None:
    """The names and words of a metric, each by itself."""
    for column in metric.covariates:
        check_text("covariate", column)
    for at, column in enumerate(metric.covariates):
        if column in metric.covariates[:at]:
            route = f"covariate={list(dict.fromkeys(metric.covariates))}"
            reason = "it is named twice"
            refuse("invalid_option", field="covariate", value=column, route=route, reason=reason)
    check_text("name", metric.name, "the metric's name")
    if metric.description is not None:
        check_text("description", metric.description, "what the metric measures")
    check_choice("missing", metric.missing, MISSING)
    check_choice("covariate_missing", metric.covariate_missing, COVARIATE_MISSING)
    if metric.covariate_missing != "refuse" and not metric.adjusted:
        route = "covariate='<column>' or without covariate_missing="
        conflict("covariate_missing", metric.covariate_missing, route)
    after = [name for name in metric.measured if name not in metric.before]
    measured = [column for column in metric.covariates if column in after]
    if measured:
        others = [column for column in metric.covariates if column not in after]
        route = "covariate='<a column from before the experiment>' or without covariate="
        reason = "it is what the metric measures"
        if others:
            route = f"covariate={others!r}"
        elif metric.index is not None:  # one of its own covariates serves too
            route = "".join(f"covariate={name!r} or " for name in metric.before[:1]) + route
            reason = "it is from after exposure, and adjusting by it takes the effect out"
        conflict("covariate", measured[0], route, reason)


def _check_limits(metric: Metric) -> dict[str, object]:
    """The limits and the window as plain numbers, refused unless in order and in whole days."""
    found: dict[str, object] = {}
    for which in ("cap", "floor"):
        if getattr(metric, which) is not None:
            found[which] = check_number(which, getattr(metric, which))
    if len(found) == 2 and metric.floor >= metric.cap:
        route = f"floor=<a number below {metric.cap}> or without floor="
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
        if metric.days is not None:
            conflict("band", metric.band, "without days= or without band=")
        first, after = check_band(metric.band)
        found["band"] = (first, after)
        # One window, one form: what `days=`, or no window at all, says already.
        if first == 0 and metric.kind != "conversion":
            found |= {"band": None, "days": after}
    return found


def _check_kind(metric: Metric) -> dict[str, object]:
    """A kind's own option, refused when missing, unusable or at odds with a covariate."""
    if metric.prior is not None and not has_kind(metric.prior):
        route = "prior=<a prior of incr.bayes> or without prior="
        refuse("invalid_option", field="prior", value=metric.prior, route=route)
    if metric.kind == "quantile":
        if metric.role == "guardrail":
            _refuse_option("quantile", metric.outcome, "role", metric.role)
        return {"q": check_fraction("q", metric.q, 0.9)}
    if metric.kind == "custom" and not callable(metric.fn):
        route = "fn=<a function of your own>"
        refuse("invalid_option", field="fn", value=metric.fn, route=route)
    check_choice("takes", metric.takes, TAKES)
    if metric.method is not None:
        check_choice("method", metric.method, ("exact",))
        if metric.adjusted:
            route, reason = "without covariate= or without method=", "the exact test takes none"
            value = ", ".join(metric.covariates)
            refuse("unsupported", field="covariate", value=value, route=route, reason=reason)
    return {}


def _check_role(metric: Metric) -> dict[str, object]:
    """The margin as a number; a guardrail without one, or a margin without a side, is refused."""
    if metric.role is not None:
        check_choice("role", metric.role, ROLES)
    if metric.better is not None:
        check_choice("better", metric.better, BETTER)
    margins = {
        name: check_number(name, getattr(metric, name), above=0.0)
        for name in _MARGINS
        if getattr(metric, name) is not None
    }
    guards = metric.role == "guardrail"
    if guards and not margins:
        side = "" if metric.better else ", better=<one of 'higher', 'lower'>"
        route = f"margin_lift=<a fraction of control's value>{side}"
        route += f" or margin_diff=<a loss in its units>{side}"
        reason = "a guardrail needs the loss you accept"
        refuse("missing_option", field="margin_lift", value=None, route=route, reason=reason)
    if metric.better is None and margins:
        route, reason = "better='higher' or better='lower'", "a margin needs its good side"
        if not guards:
            route += "".join(f" or without {name}=" for name in margins)
        refuse("missing_option", field="better", value=None, route=route, reason=reason)
    if len(margins) == 2:
        conflict("margin_lift", metric.margin_lift, "without margin_lift= or without margin_diff=")
    if metric.better == "higher" and (metric.margin_lift or 0.0) >= 1.0:
        route = "margin_lift=<a number below 1>"
        route += " or margin_diff=<a loss in its units> without margin_lift="
        reason = "a loss of all of control's value or more cannot be tested as a lift"
        value = metric.margin_lift
        refuse("out_of_range", field="margin_lift", value=value, route=route, reason=reason)
    if margins.get("margin_lift", 0.0) > MOST_LIFT:
        route = f"margin_lift=<a fraction of control's value, at most {MOST_LIFT:,.0f}>"
        value = metric.margin_lift
        refuse("out_of_range", field="margin_lift", value=value, route=route)
    if metric.kind == "conversion" and margins.get("margin_diff", 0.0) >= 1.0:
        route = "margin_diff=<a share of the units below 1, such as 0.02 for two points>"
        reason = "a rate cannot move by all of the units or more"
        value = metric.margin_diff
        refuse("out_of_range", field="margin_diff", value=value, route=route, reason=reason)
    return margins


def has_kind(value: object) -> bool:
    """Whether this is a unit's value or a design: it says its kind, and is no class by mistake."""
    return isinstance(getattr(value, "kind", None), str) and not isinstance(value, type)


def conflict(field: str, value: object, route: str, reason: str | None = None) -> NoReturn:
    """Refuse an option that repeats or contradicts another one."""
    refuse("conflicting_option", field=field, value=value, route=route, reason=reason)


def check_band(band: object) -> tuple[int, int | None]:
    """A band as its first day and the first day after it, None without an end, in whole days."""
    first, after = band if isinstance(band, list | tuple) and len(band) == 2 else (band, None)
    first = check_count("band", first, least=0)
    after = None if after is None else check_count("band", after, least=0)
    if after is not None and after <= first:
        route, reason = f"band=({first}, {first + 1})", "the second day is the first left out"
        refuse("invalid_option", field="band", value=after, route=route, reason=reason)
    return first, after


def band_days(value: object) -> tuple[int, int | None] | None:
    """A band as its first day and its end, when it holds a day: `a`, or `a` and a later `b`."""
    first, after = value if isinstance(value, list | tuple) and len(value) == 2 else (value, None)
    if not isinstance(first, Integral) or first < 0:
        return None
    if after is not None and not (isinstance(after, Integral) and after > first):
        return None
    return first, after


def _refuse_option(made_by: str, column: object, option: str, value: object) -> NoReturn:
    """Refuse an option its function does not take: one of another kind, or no option at all."""
    allowed = tuple(signature(KINDS[made_by]).parameters)[:-1]
    if option not in {one.name for one in fields(Metric)} | {"covariate"}:
        reason = f"incr.{made_by} has no such option"
        route = f"without {option}="
        limit = {"upper_percentile": "cap", "lower_percentile": "floor"}.get(option)
        if limit in allowed:
            reason = "a limit is a fixed value, not taken from the outcomes it limits"
            route = f"{limit}=<that percentile of the column before the experiment> {route}"
        refuse(
            "invalid_option", field=option, value=value, allowed=allowed, route=route, reason=reason
        )
    route, reason = f"without {option}=", f"incr.{made_by} does not take it"
    window = band_days(value) if made_by == "conversion" and option == "band" else None
    if window is not None:
        first, after = window
        if first > 0:
            reason = "a conversion from a later day on is retention"
            route = f"incr.retention({column!r}, band={value!r}) or {route}"
        elif after is not None:  # a window from the day of entry on
            route = f"days={after!r} {route}"
    elif made_by == "quantile" and option in ("role", *_MARGINS):
        reason = "a quantile has no test against a margin; count the units over a limit instead"
        limit = f"<a 0/1 column: {column} over your limit>"
        route = (
            f"incr.conversion('{limit}', role='guardrail', better='lower', margin_diff=<a loss>)"
        )
        route += " or without role=" + ("" if option == "role" else f" and {option}=")
    elif made_by == "quantile" and option in ("days", "band"):
        reason = (
            "a percentile over a window of days is not built yet; instead, give data= the rows of "
            "those days alone, for the units that have had them all"
        )
    elif made_by == "ratio" and option in ("cap", "floor"):
        reason = "limit the numerator column before the call"
    elif made_by == "custom":
        if option in ("role", "better", *_MARGINS):
            reason = "it is reported and never decides"
        else:
            reason = "do the same inside fn"
    refuse("unsupported", field=option, value=value, allowed=allowed, route=route, reason=reason)
