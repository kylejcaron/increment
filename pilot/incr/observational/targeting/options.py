"""The options of a call, checked before any data is read.

Section numbers are those of pilot/features/cate_targeting/method.md.
"""

import math
from collections.abc import Mapping, Sequence
from numbers import Integral, Real

from incr import _units
from incr.design import Observational
from incr.errors import check_choice, check_count, hidden, refuse
from incr.metrics import Metric, written
from incr.observational.targeting.model import Recipe
from incr.spec import Spec

COUNTED = ("units", "clusters")
DRAWS = 999  # of clusters


def recipe_of(vary_by: object, adjust: object, knots: object) -> Recipe:
    """The model asked for, checked without data."""
    varying, other = _names("vary_by", vary_by), _names("adjust", adjust)
    if not varying:
        reason = "without one the effect is the same for everybody"
        route = "vary_by=['<column>'], or incr.analyze(..., covariate=[...]) for the average alone"
        refuse("missing_option", field="vary_by", value=None, route=route, reason=reason)
    other = tuple(name for name in other if name not in varying)
    if knots is not None and not isinstance(knots, Mapping):
        refuse("invalid_option", field="knots", value=knots, route="knots={'<column>': 3}")
    found = {}
    for name, given in (knots or {}).items():
        if name not in (*varying, *other):
            route = f"vary_by=[..., {name!r}] or without it in knots="
            refuse("conflicting_option", field="knots", value=name, route=route)
        found[name] = _knots(name, given)
    return Recipe(varying, other, found)


def _names(field: str, given: object) -> tuple[str, ...]:
    listed = isinstance(given, Sequence) and not isinstance(given, str)
    if not listed or not all(isinstance(one, str) and one.strip() for one in given):
        value = given if isinstance(given, str) else hidden(given)
        refuse("invalid_option", field=field, value=value, route=f"{field}=['<column>']")
    return tuple(dict.fromkeys(given))


def _knots(name: str, given: object) -> int | tuple[float, ...]:
    """How many knots, or where they lie."""
    if isinstance(given, Integral) and not isinstance(given, bool) and given > 0:
        return int(given)
    listed = isinstance(given, list | tuple) and given
    if listed and all(isinstance(one, Real) and not isinstance(one, bool) for one in given):
        places = tuple(map(float, given))
        rising = all(one < after for one, after in zip(places, places[1:], strict=False))
        if rising and all(map(math.isfinite, places)):
            return places
    allowed = "how many, 1 or more, or a list of rising values of the column"
    route = f"knots={{{name!r}: 3}}"
    refuse("invalid_option", field="knots", value=given, allowed=allowed, route=route)


def declared(
    spec: Spec | None,
    metric: str | None,
    recipe: Recipe,
    weigh: str,
    given: Mapping[str, object],
    *,
    ranks: bool = True,
) -> Spec:
    """The spec with the one metric asked about, refused for what needs no data to see; `ranks`
    when the units are to be ranked.
    """
    check_choice("weigh", weigh, COUNTED)
    spec = (spec or Spec()).adding(**given)
    found = _metric(spec, metric)
    _check_spec(spec, found, recipe, ranks=ranks)
    if weigh == "clusters" and getattr(spec.design, "cluster", None) is None:
        _refuse_unclustered("weigh", weigh)
    return spec.replace(metrics=[found])


def drawing(
    design: object, draws: int | None, seed: int | None, *, picks: bool = False
) -> tuple[int, int]:
    """The draws and their seed, refused where nothing is drawn; `picks`: units are drawn too."""
    clustered = getattr(design, "cluster", None) is not None
    drawn = {"draws": clustered, "seed": clustered or picks}
    for name, value in (("draws", draws), ("seed", seed)):
        if value is not None and not drawn[name]:
            reason, route = "nothing is drawn: units are split by a hash of ids", f"without {name}="
            refuse("conflicting_option", field=name, value=value, route=route, reason=reason)
    draws = DRAWS if draws is None else check_count("draws", draws, least=2)
    return draws, 0 if seed is None else check_count("seed", seed, least=0)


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
    faults = {"by": "vary_by=[...] says how the effect varies"}
    faults |= {
        "trend": "units are compared as a whole",
        "sequential": "the check holds for one look",
    }
    for name, reason in faults.items():
        if getattr(spec, name) is not None:
            value = getattr(spec, name)
            route = f"spec.replace({name}=None)"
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
    for name in (*recipe.vary_by, *recipe.adjust, *getattr(design, "adjust", ())):
        taken = {metric.outcome: "outcome", spec.arm: "arm", spec.unit: "unit"}
        taken |= {getattr(design, "cluster", None): "cluster"}
        if name in taken:
            field = "vary_by" if name in recipe.vary_by else "adjust"
            route = f"{field}=<the list without {name!r}>"
            reason = (
                f"it is the {taken[name]} column, and a covariate is known before the experiment"
            )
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


def by_clusters(deploy: str | None, design: object) -> bool:
    """Whether a rule treats whole clusters: as they were drawn, unless `deploy` says otherwise."""
    clustered = getattr(design, "cluster", None) is not None
    if deploy is None:
        return clustered and design.kind == "randomized"
    check_choice("deploy", deploy, COUNTED)
    if deploy == "clusters" and not clustered:
        _refuse_unclustered("deploy", deploy)
    return deploy == "clusters"


def _refuse_unclustered(field: str, value: object) -> None:
    route = f"design=incr.Randomized(cluster='<column>') or without {field}="
    reason = "the design names no clusters"
    refuse("conflicting_option", field=field, value=value, route=route, reason=reason)
