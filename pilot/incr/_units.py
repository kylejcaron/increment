"""The only file that names units: which module serves a word, and what such a module may define.

A unit's value (a schedule, a prior, a look's state) carries `kind`, the word it is served by, and
`to_dict()`, plain data its unit's `load` reads back. The kinds of design.py are the core's own to
load, so a look's state needs another word than "sequential". A design or a data source that already says
which columns are which carries `declares`, such as {"arm": "variant", "control": "control"}.
"""

from collections.abc import Callable, Iterable
from importlib import import_module
from types import ModuleType

from incr.errors import refuse

# The word a user's option, design or data source goes by -> the module with its functions.
UNITS = {"switchback": "incr.switchback"}

# The names reached as `incr.<name>` -> their module, loaded at first use.
NAMESPACES = {"switchback": "incr.switchback"}

# What such a module may define, with the parameters it is called with (None: `solve` is settled
# with planning.py). Each returns what CORE.md says; the types are in cells.py.
FUNCTIONS: dict[str, tuple[str, ...] | None] = {
    "check": ("spec",),  # -> None, or a refusal
    "needs": ("metric", "spec", "schema"),  # -> Needs
    # -> list[Cell]. Called for each metric; the leading design's is called once more, with None for
    # the metric, for the cells of the whole call, such as each arm's uptake; it may have none.
    "cells": ("reading", "metric", "spec"),
    "read": ("data", "spec", "needs"),  # needs: metric name -> Needs; -> Reading
    "add": ("row", "metric", "test"),  # -> extra columns, name to value
    "look": ("reading", "spec", "previous"),  # -> (list[Row], state)
    "solve": None,  # -> Plan
    "baseline": ("data", "metric", "design"),  # -> Baseline
    "load": ("saved",),  # what `to_dict` gave, with its kind -> the value
}


def words(design: object, metrics: Iterable, sequential: object) -> list[str]:
    """The words a declaration uses without its data, the leading unit first.

    One covariate is no word here: the core serves a number, and only data tells a category.
    """
    metrics = tuple(metrics)
    found = [design.kind, *(metric.kind for metric in metrics)]
    found += ["covariate" for metric in metrics if len(metric.covariates) > 1]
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
