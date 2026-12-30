"""Comparisons that were not randomized: units chose their arm, and declared covariates are to
explain the choice. Section numbers are those of docs/development/methods/observational.md.
"""

from collections.abc import Callable
from dataclasses import replace
from functools import partial

from increment import compare
from increment.cells import Cell, Key, Needs, Note, Reading, Row, Schema, Test
from increment.errors import refuse
from increment.metrics import Metric, written
from increment.observational import clusters, estimate
from increment.observational.sensitivity import Sensitivity as Sensitivity
from increment.observational.sensitivity import SensitivityRow as SensitivityRow
from increment.observational.sensitivity import sensitivity as sensitivity
from increment.spec import Spec

__all__ = ["Sensitivity", "sensitivity"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


def check(spec: Spec) -> None:
    """Refuse what no estimate of units that chose their arm exists for, before data is read."""
    design = spec.design
    for name in ("by", "trend"):
        value = getattr(spec, name)
        if value is not None:
            reason = "units that chose their arm are compared as a whole"
            route = f"without {name}=, on the rows of one segment or up to one day"
            refuse("unsupported", field=name, value=value, route=route, reason=reason)
    if spec.arm in design.adjust:
        route = f"adjust=<the list without {spec.arm!r}>"
        reason = "it is the arm column"
        refuse("conflicting_option", field="adjust", value=spec.arm, route=route, reason=reason)
    for metric in spec.metrics or ():
        _check_metric(metric, spec)


def _check_metric(metric: Metric, spec: Spec) -> None:
    call, adjusted = written(metric), spec.design.method != "unadjusted"
    for column in metric.measured:
        if column in spec.design.adjust and column not in metric.before:
            route = f"adjust=<the list without {column!r}>"
            reason = "an outcome cannot explain a choice made before it"
            refuse("conflicting_option", field="adjust", value=column, route=route, reason=reason)
    if metric.kind == "ratio" and adjusted:  # a quantile's and a custom statistic's unit refuse
        reason = "a ratio has no adjusted estimate"
        parts = " and ".join(f"incr.mean({column!r})" for column in metric.measured)
        route = f"without {call}, or {parts}"
        refuse("unsupported", field="metrics", value=metric.name, route=route, reason=reason)
    if metric.adjusted:
        columns = ", ".join(metric.covariates)
        route = f"{call} without covariate=, and its columns in adjust="
        reason = "the design names what is adjusted for, for every metric"
        refuse("unsupported", field="covariate", value=columns, route=route, reason=reason)
    if metric.method is not None and adjusted:
        route, reason = f"{call} without method=", "the exact test cannot be adjusted"
        refuse("unsupported", field="method", value=metric.method, route=route, reason=reason)


def needs(metric: Metric, spec: Spec, schema: Schema) -> Needs:
    """Each unit's outcome and covariates; sums alone for two arms side by side."""
    design = spec.design
    if design.method == "unadjusted":
        return Needs(values=design.cluster is not None)
    for name in design.adjust if schema else ():
        if schema.get(name) in (None, "time"):
            allowed = tuple(column for column, holds in schema.items() if holds != "time")
            route = "adjust=[<columns of numbers, truth values or text>]"
            code = "unknown_column"
            refuse(code, field="adjust", value=name, allowed=allowed, route=route)
    return Needs(columns=design.adjust, values=True)


def cells(reading: Reading, metric: Metric | None, spec: Spec) -> list[Cell]:
    """A metric's comparison of every treatment arm with control; none belongs to the whole call."""
    if metric is None:
        return []
    design = spec.design
    if design.method != "unadjusted":
        found = estimate.cells(reading, metric, design)
        named = ", ".join(map(repr, design.adjust))
        says = (
            f"a difference is the arm's effect only if {named} explain every reason for the choice "
            "that also moves the outcome"
        )
    else:
        found = (clusters.cells if design.cluster else compare.cells)(reading, metric)
        found = [_unadjusted(cell) for cell in found]
        says = "nothing is adjusted for, so a difference need not be the arm's effect"
    message = f"this is not an experiment: units chose their arm, and {says}"
    note = Note("not_randomized", message, details={"adjusted_for": [*design.adjust]})
    return [replace(found[0], notes=(note, *found[0].notes)), *found[1:]]


def _unadjusted(cell: Cell) -> Cell:
    """The cell under a key that no experiment's row has."""
    key = cell.key._replace(estimand="unadjusted")
    return replace(cell, key=key, cut=partial(_keyed, cell.cut, key))


def _keyed(cut: Callable[[Test], Row], key: Key, test: Test) -> Row:
    return replace(cut(test), key=key)
