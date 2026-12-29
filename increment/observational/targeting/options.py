"""The options of a call, checked before any data is read.

Section numbers are those of docs/development/methods/cate_targeting.md.
"""

from collections.abc import Mapping, Sequence

from increment import _units
from increment.design import Observational
from increment.errors import hidden, refuse
from increment.metrics import Metric, written
from increment.observational.targeting.model import Recipe
from increment.spec import Spec


def _scored_route(metric: Metric, outcome: str, *, by_day: bool) -> str:
    """The way to a long-term metric's column, for a call that cannot have the metric itself.

    `by_day`: the call's table is by user and day.
    """
    column = f"{outcome}_index"
    table = (
        "<a table with one row per user and no gaps, each column over the user's full window alone>"
    )
    route = f"data=index.score({table}) and "
    route += f"incr.mean({column!r}) in place of {written(metric)}"
    return route + (" without date=" if by_day else "")


def recipe_of(vary_by: object, adjust: object) -> Recipe:
    """The model asked for, checked without data."""
    varying, other = _names("vary_by", vary_by), _names("adjust", adjust)
    if not varying:
        reason = "without one the effect is the same for everybody"
        route = "vary_by=['<column>'], or incr.analyze(..., covariate=[...]) for the average alone"
        refuse("missing_option", field="vary_by", value=None, route=route, reason=reason)
    return Recipe(varying, tuple(name for name in other if name not in varying))


def _names(field: str, given: object) -> tuple[str, ...]:
    listed = isinstance(given, Sequence) and not isinstance(given, str)
    if not listed or not all(isinstance(one, str) and one.strip() for one in given):
        value = given if isinstance(given, str) else hidden(given)
        refuse("invalid_option", field=field, value=value, route=f"{field}=['<column>']")
    return tuple(dict.fromkeys(given))


def _listed(given: object) -> list[Metric]:
    """The metrics a call or spec gives: one metric, or a list of them."""
    if isinstance(given, Metric):
        return [given]
    if isinstance(given, Sequence) and not isinstance(given, str):
        return [one for one in given if isinstance(one, Metric)]
    return []


def _asked(listed: list[Metric], metric: str | None) -> Metric | None:
    """The one metric asked about: the one `metric` names, or the only one listed."""
    if metric is None:
        return listed[0] if len(listed) == 1 else None
    return {one.name: one for one in listed}.get(metric)


def declared(
    spec: Spec | None,
    metric: str | None,
    recipe: Recipe,
    given: Mapping[str, object],
    *,
    ranks: bool = True,
) -> Spec:
    """The spec with the one metric asked about, refused for what needs no data to see; `ranks`
    when the units are to be ranked.
    """
    listed = given.get("metrics")
    if listed is None and spec is not None:
        listed = spec.metrics
    asked = _asked(_listed(listed), metric)
    if asked is not None and asked.index is not None:
        # a long-term metric is refused with its scored route before a design it cannot take
        date = given.get("date")
        if date is None and spec is not None:
            date = spec.date
        _metric(Spec().adding(metrics=[asked], date=date), asked.name)
    spec = (spec or Spec()).adding(**given)
    found = _metric(spec, metric)
    _check_spec(spec, found, recipe, ranks=ranks)
    return spec.replace(metrics=[found])


def _metric(spec: Spec, name: str | None) -> Metric:
    """The one metric asked about, of a kind whose effect a mean describes."""
    metrics = {metric.name: metric for metric in spec.metrics or ()}
    if name is None and len(metrics) == 1:
        name = next(iter(metrics))
    if not metrics:
        route = "metrics=[incr.mean('<column>')]"
        refuse("missing_option", field="metrics", value=None, route=route)
    if name is None or name not in metrics:
        code = "missing_option" if name is None else "unknown_metric"
        route = f"metric=<one of {', '.join(map(repr, metrics))}>"
        refuse(code, field="metric", value=name, allowed=tuple(metrics), route=route)
    found = metrics[name]
    if found.index is not None:
        route = _scored_route(found, found.index.outcome, by_day=spec.date is not None)
        reason = "a rule is fitted on one column of the table, which the index is once scored"
        refuse("unsupported", field="metric", value=name, route=route, reason=reason)
    if found.kind not in ("mean", "conversion"):
        route = " and ".join(f"incr.mean({column!r})" for column in found.measured)
        route += ", each in a call of its own" if found.kind == "ratio" else ""
        reason = f"the effect on a {found.kind} is no average of effects on single units"
        refuse("unsupported", field="metric", value=name, route=route, reason=reason)
    if found.adjusted:
        route = f"adjust={list(found.covariates)}, and {written(found)} without covariate="
        columns, reason = ", ".join(found.covariates), "the model names its covariates itself"
        refuse("unsupported", field="covariate", value=columns, route=route, reason=reason)
    return found


def _check_spec(spec: Spec, metric: Metric, recipe: Recipe, *, ranks: bool) -> None:
    """What a spec made for another call may hold and this one cannot answer."""
    faults = {
        "by": "vary_by=[...] says how the effect varies",
        "trend": "units are compared as a whole",
        "sequential": "the check holds for one look",
    }
    for name, reason in faults.items():
        if getattr(spec, name) is not None:
            value, route = getattr(spec, name), f"spec.replace({name}=None)"
            refuse("unsupported", field=name, value=value, route=route, reason=reason)
    if spec.alternative != "two-sided":
        value, route = spec.alternative, "spec.replace(alternative=None)"
        reason = "the check of a ranking is always one-sided, and every interval two-sided"
        refuse("unsupported", field="alternative", value=value, route=route, reason=reason)
    if metric.prior is not None:
        route, reason = f"{written(metric)} without prior=", "no part of the answer is a posterior"
        refuse("unsupported", field="prior", value=metric.name, route=route, reason=reason)
    design = spec.design
    if design.kind not in ("randomized", "observational") or _units.find(design.kind, "read"):
        route, reason = "design=incr.Randomized(...)", "units must have an arm of their own"
        refuse("unsupported", field="design", value=design.kind, route=route, reason=reason)
    if design.kind == "observational":
        _check_chosen(design, ranks=ranks)
    taken = {metric.outcome: "outcome", spec.arm: "arm", spec.unit: "unit"}
    taken |= {getattr(design, "cluster", None): "cluster"}
    for name in (*recipe.vary_by, *recipe.adjust, *getattr(design, "adjust", ())):
        if name in taken:
            field = "vary_by" if name in recipe.vary_by else "adjust"
            route = f"{field}=<the list without {name!r}>"
            what = f"it is the {taken[name]} column"
            reason = f"{what}, and a covariate is known before the experiment"
            refuse("conflicting_option", field=field, value=name, route=route, reason=reason)


def _check_chosen(design: Observational, *, ranks: bool) -> None:
    """The options of an observational design that the check of a ranking does not take (§4)."""
    if not ranks:
        route = "incr.targeting.validate(...) or .rule(...), which weigh by the choice of arm"
        reason = "the model of the effect is for arms that were drawn"
        refuse("unsupported", field="design", value=design.kind, route=route, reason=reason)
    if design.method == "unadjusted":
        route, reason = "method='aipw'", "units that chose their arm differ without the treatment"
        refuse("unsupported", field="method", value=design.method, route=route, reason=reason)
    if design.missing != "refuse":
        route = "missing='refuse' and a table with every covariate filled"
        refuse("unsupported", field="missing", value=design.missing, route=route)
    if design.max_imbalance is not None:
        route = "without max_imbalance=, and read the balance in incr.analyze"
        refuse("unsupported", field="max_imbalance", value=design.max_imbalance, route=route)
