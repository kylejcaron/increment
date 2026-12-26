"""incr: compare the arms of an experiment, from a dataframe or a summary of one."""

import json
import os
from importlib import import_module
from importlib.metadata import distributions
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote

from incr import _units


def _installed() -> str:
    """The version of the install that this very file lies in, a wheel or an editable one;
    "unreleased" from a checkout, whatever is installed beside it.
    """
    here, own = Path(__file__).resolve(), Path(__name__, "__init__.py")
    for found in distributions(name="increment"):
        places = [Path(str(found.locate_file(own)))]
        try:
            origin = json.loads(found.read_text("direct_url.json") or "{}")
            if origin.get("dir_info", {}).get("editable"):  # then it names the folder it runs from
                root = unquote(origin["url"].removeprefix("file://"))
                places.append(Path(root.lstrip("/") if os.name == "nt" else root) / own)
            if here in (place.resolve() for place in places):
                return (found.metadata or {}).get("Version") or "unreleased"
        except (OSError, LookupError, ValueError):  # damaged: no reason not to load the package
            continue
    return "unreleased"


__version__ = _installed()  # also what a saved file says wrote it

if TYPE_CHECKING:  # every public name and namespace once more, for type checkers and editors
    from incr import assignment as assignment
    from incr import bayes as bayes
    from incr import dashboard as dashboard
    from incr import health as health
    from incr import heterogeneity as heterogeneity
    from incr import logged_policy as logged_policy
    from incr import observational as observational
    from incr import overlap as overlap
    from incr import sitewide as sitewide
    from incr import switchback as switchback
    from incr import warehouse as warehouse
    from incr.analysis import analyze as analyze
    from incr.analysis import summarize as summarize
    from incr.cells import Decision as Decision
    from incr.design import Encouragement as Encouragement
    from incr.design import Observational as Observational
    from incr.design import Randomized as Randomized
    from incr.design import Sequential as Sequential
    from incr.errors import IncrError as IncrError
    from incr.errors import InvalidArgument as InvalidArgument
    from incr.errors import InvalidData as InvalidData
    from incr.errors import InvalidDefinition as InvalidDefinition
    from incr.errors import OutOfRange as OutOfRange
    from incr.errors import StaleArtifact as StaleArtifact
    from incr.errors import Unsupported as Unsupported
    from incr.metrics import Metric as Metric
    from incr.metrics import conversion as conversion
    from incr.metrics import custom as custom
    from incr.metrics import mean as mean
    from incr.metrics import quantile as quantile
    from incr.metrics import ratio as ratio
    from incr.metrics import retention as retention
    from incr.observational import targeting as targeting
    from incr.planning import Baseline as Baseline
    from incr.planning import Plan as Plan
    from incr.planning import mde as mde
    from incr.planning import power as power
    from incr.planning import sample_size as sample_size
    from incr.result import Result as Result
    from incr.result import load as load
    from incr.spec import Spec as Spec
    from incr.store import Store as Store
    from incr.summary import Summary as Summary
    from incr.warehouse import measure as measure
    from incr.warehouse.exposures import Exposures as Exposures
    from incr.words import explain as explain

# Every public name -> its module, loaded at first use: NumPy and SciPy take most of a second.
_HOMES = {
    name: f"incr.{module}"
    for module, names in {
        "analysis": ("analyze", "summarize"),
        "cells": ("Decision",),
        "design": ("Encouragement", "Observational", "Randomized", "Sequential"),
        "errors": ("IncrError", "InvalidArgument", "InvalidData", "InvalidDefinition")
        + ("OutOfRange", "StaleArtifact", "Unsupported"),
        "metrics": ("Metric", "conversion", "custom", "mean", "quantile", "ratio", "retention"),
        "planning": ("Baseline", "Plan", "mde", "power", "sample_size"),
        "result": ("Result", "load"),
        "spec": ("Spec",),
        "summary": ("Summary",),
        "words": ("explain",),
    }.items()
    for name in names
} | _units.NAMES

__all__ = list(_HOMES)


if not TYPE_CHECKING:  # a type checker that saw this would accept every misspelt name

    def __getattr__(name: str) -> object:
        """A public name, or a unit's namespace such as `incr.switchback`, loaded at first use."""
        if name in _HOMES:
            globals()[name] = found = getattr(import_module(_HOMES[name]), name)
            return found
        if name in _units.NAMESPACES:
            return import_module(_units.NAMESPACES[name])
        raise AttributeError(f"module 'incr' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*_HOMES, *_units.NAMESPACES, "__version__"])
