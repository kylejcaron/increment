"""The only file that names units: which module serves a word, and what such a module may define.

A unit's value (a schedule, a prior) carries `kind`, the word it is served by, and `to_dict()`, plain
data its unit's `load` reads back; the kinds of design.py are the core's own to load. A design or a
data source that already says which columns are which carries `declares`, such as
{"arm": "variant", "control": "control"}. A data source that measures its units after exposure, such
as an `Exposures`, carries `measures`: name -> a value whose `last` is the last day after exposure it
waits for.
"""

from collections.abc import Callable, Iterable
from importlib import import_module

from increment.errors import refuse

# The word a user's option, design or data source goes by -> the module with its functions.
UNITS = {
    "covariate": "increment.cuped",
    "custom": "increment.statistics",
    "encouragement": "increment.encouragement",
    "exposures": "increment.warehouse.api",
    "ibis": "increment.warehouse.api",  # a table of a warehouse, which has no word of its own
    "index": "increment.surrogate.index",
    "interleaved": "increment.interleaving",
    "long_term": "increment.surrogate.unit",
    "observational": "increment.observational",
    "prior": "increment.bayes",
    "quantile": "increment.quantiles",
    "segment_pair": "increment.heterogeneity.sizing",
    "sequential": "increment.sequential",
    "switchback": "increment.switchback.api",
    "targeting_rule": "increment.observational.targeting.rule",  # in a saved file alone
}

# How a user writes a word that a call may have to do without.
WRITTEN = {
    "covariate": "covariate=",
    "custom": "the metric incr.custom(...)",
    "encouragement": "design=incr.Encouragement(...)",
    "interleaved": "design=incr.Interleaved(...)",
    "long_term": "the metric incr.long_term(...)",
    "observational": "design=incr.Observational(...)",
    "prior": "prior=",
    "quantile": "the metric incr.quantile(...)",
    "sequential": "sequential=",
    "switchback": "a switchback schedule as design=",
}

# The words whose plans have no days, each with why.
UNDATED = {
    "segment_pair": "two segments are sized together in units",
    "switchback": "a switchback is sized in cycles, and its schedule's step_length is its calendar",
}

# The names reached as `incr.<name>` -> their module, loaded at first use.
NAMESPACES = {
    "assignment": "increment.assignment",
    "bayes": "increment.bayes",
    "dashboard": "increment.dashboard",
    "health": "increment.health",
    "logged_policy": "increment.logged_policy",
    "overlap": "increment.overlap",
    "sitewide": "increment.sitewide",
    "surrogate": "increment.surrogate",
    "observational": "increment.observational",
    "heterogeneity": "increment.heterogeneity",
    "measure": "increment.warehouse.measure",
    "switchback": "increment.switchback",
    "targeting": "increment.observational.targeting",
    "warehouse": "increment.warehouse",
}

# The modules with a table REASONS of codes that `cells.py` does not have.
VOCABULARIES = (
    "increment.bayes",
    "increment.health",
    "increment.heterogeneity.answers",
    "increment.logged_policy",
    "increment.observational.targeting.validate",
    "increment.overlap",
    "increment.sitewide",
    "increment.switchback.planning.plan",
)

# Names at the top level of `incr` that a unit defines -> their module, loaded at first use.
NAMES = {"Exposures": "increment.warehouse.exposures", "Store": "increment.store"}

# What such a module may define, with the parameters it is called with. Each returns what core.md
# says; the types are in cells.py, and those of sizing in planning.py.
# Beside these, `unfilled`: the names of the default columns that a leading unit never fills.
FUNCTIONS: dict[str, tuple[str, ...]] = {
    "check": ("spec",),  # -> None, or a refusal
    "needs": ("metric", "spec", "schema"),  # -> Needs
    # -> list[Cell]. Called for each metric; the leading design's is called once more, with None for
    # the metric, for the cells of the whole call, such as each arm's uptake; it may have none.
    "cells": ("reading", "metric", "spec"),
    "read": ("data", "spec", "needs"),  # needs: metric name -> Needs; -> Reading
    # of a design with a `read` of its own -> the SQL it sends for data in a warehouse
    "sql": ("data", "spec"),
    "schema": ("data",),  # of a data source -> cells.Schema, what each name of it holds
    # -> reading.Summary, split by each column of `by` and, as the spec says, by day
    "summary": ("data", "spec", "by", "needs"),
    # of a warehouse's data -> (a row per unit in memory, the spec that reads those rows)
    "units": ("data", "spec"),
    # of a warehouse's data and one metric -> (its Summary without needs, {arm: {(i, j, k): the sum
    # over units of three columns' distances from `Moments.ref`, i <= j <= k}}, {arm: its clusters
    # none of whose units has its window over}); of clusters the last alone, of units not that
    "pilot": ("data", "spec"),
    # of a log's one metric -> (its first day, its days of entry, its whole weeks, whether its
    # windows end, {arm: {(week, day of entry): pilot.EntryDay}}), or None
    "entries": ("data", "spec"),
    # of a source -> (it without the units that have no arm, how many), or (it, None) if it says so
    "armed": ("data", "spec"),
    # of a source with events -> (Reading, {column: the whole site's total}, (first day, last day))
    "site": ("data", "spec"),
    "add": ("row", "metric", "test"),  # -> extra columns, name to value
    "remarks": ("rows",),  # -> notes on the finished rows: all of the call, not only its own
    # -> (list[Row], notes, state, sizes): the state is plain data, kept on `Result.look`; `sizes`
    # is the check of the arm sizes at this look, and returned the worst so far. `freeze` names
    # the metrics read from now on, only on the units that `previous` held.
    "look": ("reading", "spec", "previous", "freeze", "sizes"),
    "solve": ("request",),  # a planning.Request -> planning.Plan, or the unit's own result
    # of a warehouse's table of entry events -> pyarrow: day, new units first seen then; the last
    # day of any row too, with 0
    "traffic": ("data", "unit", "date"),
    # of a plan of looks -> (share of its units come, chance to stop there) at each; they add to 1
    "stops": ("request", "plan"),
    "baseline": ("data", "metric", "spec"),  # -> a value with a kind, which `solve` is found by
    # What the covariates leave of the first arm's columns: (by outcome and unit, slopes).
    "residuals": ("metric", "sums", "rows", "values"),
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
        reason, route = "this release does not do this yet", f"without {WRITTEN.get(word, word)}"
        refuse("unsupported", field="feature", value=word, route=route, reason=reason)
    return found


def vocabularies() -> dict[str, str]:
    """The reasons that units give in words of their own, each with its sentence."""
    found: dict[str, str] = {}
    for module in VOCABULARIES:
        found |= import_module(module).REASONS
    return found
