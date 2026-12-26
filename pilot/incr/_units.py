"""The only file that names units: which module serves a word, and what such a module may define.

A unit's value (a schedule, a prior) carries `kind`, the word it is served by, and `to_dict()`, plain
data its unit's `load` reads back; the kinds of design.py are the core's own to load. A design or a
data source that already says which columns are which carries `declares`, such as
{"arm": "variant", "control": "control"}.
"""

from collections.abc import Callable, Iterable
from importlib import import_module
from types import ModuleType

from incr.errors import refuse

# The word a user's option, design or data source goes by -> the module with its functions.
UNITS = {
    "covariate": "incr.cuped",
    "custom": "incr.statistics",
    "encouragement": "incr.encouragement",
    "exposures": "incr.warehouse.api",
    "ibis": "incr.warehouse.api",  # a table of a warehouse, which has no word of its own
    "observational": "incr.observational",
    "prior": "incr.bayes",
    "quantile": "incr.quantiles",
    "segment_pair": "incr.heterogeneity.sizing",
    "sequential": "incr.sequential",
    "switchback": "incr.switchback.api",
}

# The names reached as `incr.<name>` -> their module, loaded at first use.
NAMESPACES = {
    "assignment": "incr.assignment",
    "bayes": "incr.bayes",
    "dashboard": "incr.dashboard",
    "health": "incr.health",
    "logged_policy": "incr.logged_policy",
    "overlap": "incr.overlap",
    "observational": "incr.observational",
    "heterogeneity": "incr.heterogeneity",
    "measure": "incr.warehouse.measure",
    "switchback": "incr.switchback",
    "warehouse": "incr.warehouse",
}

# Names at the top level of `incr` that a unit defines -> their module, loaded at first use.
NAMES = {"Exposures": "incr.warehouse.exposures", "Store": "incr.store"}

# What such a module may define, with the parameters it is called with. Each returns what CORE.md
# says; the types are in cells.py, and those of sizing in planning.py.
# Beside these, `unfilled`: the names of the default columns that a leading unit never fills.
FUNCTIONS: dict[str, tuple[str, ...]] = {
    "check": ("spec",),  # -> None, or a refusal
    "needs": ("metric", "spec", "schema"),  # -> Needs
    # -> list[Cell]. Called for each metric; the leading design's is called once more, with None for
    # the metric, for the cells of the whole call, such as each arm's uptake; it may have none.
    "cells": ("reading", "metric", "spec"),
    "read": ("data", "spec", "needs"),  # needs: metric name -> Needs; -> Reading
    "schema": ("data",),  # of a data source -> cells.Schema, what each name of it holds
    # -> reading.Summary, split by each column of `by` and, as the spec says, by day
    "summary": ("data", "spec", "by", "needs"),
    "add": ("row", "metric", "test"),  # -> extra columns, name to value
    # -> (list[Row], notes, state): the state is plain data, kept on `Result.look`. `freeze` names
    # the metrics read from now on, only on the units that `previous` held.
    "look": ("reading", "spec", "previous", "freeze"),
    "solve": ("request",),  # a planning.Request -> planning.Plan, or the unit's own result
    "baseline": ("data", "metric", "spec"),  # -> a value with a kind, which `solve` is found by
    "load": ("saved",),  # what `to_dict` gave, with its kind -> the value
}


def words(design: object, metrics: Iterable, sequential: object) -> list[str]:
    """The words a declaration uses without its data, the leading unit first.

    One covariate is no word here, unless its gaps are marked: the core serves a number, and only
    data tells a category.
    """
    metrics = tuple(metrics)
    found = [design.kind, *(metric.kind for metric in metrics)]
    several = (len(m.covariates) > 1 or m.covariate_missing == "indicator" for m in metrics)
    found += ["covariate"] if any(several) else []
    found += [metric.prior.kind for metric in metrics if metric.prior is not None]
    found += [sequential.kind] if sequential is not None else []
    return list(dict.fromkeys(found))


def find(word: str, function: str) -> Callable | None:
    """A unit's function; None when no unit serves the word or it does not define the function."""
    return getattr(import_module(UNITS[word]), function, None) if word in UNITS else None


def require(word: str, function: str) -> Callable:
    """A unit's function, refused when there is none."""
    found = find(word, function)
    if found is None:
        reason = "this release does not do this yet"
        refuse("unsupported", field="feature", value=word, route=f"without {word}", reason=reason)
    return found


def namespace(name: str) -> ModuleType:
    """The module behind `incr.<name>`."""
    return import_module(NAMESPACES[name])
