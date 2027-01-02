"""incr: compare the arms of an experiment, from a dataframe or a summary of one."""

import json
import os
import sys
from importlib import import_module
from importlib.metadata import distributions
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote

from increment import _units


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
    from increment import assignment as assignment
    from increment import bayes as bayes
    from increment import dashboard as dashboard
    from increment import health as health
    from increment import heterogeneity as heterogeneity
    from increment import interleaving as interleaving
    from increment import logged_policy as logged_policy
    from increment import observational as observational
    from increment import overlap as overlap
    from increment import program as program
    from increment import sitewide as sitewide
    from increment import surrogate as surrogate
    from increment import switchback as switchback
    from increment import warehouse as warehouse
    from increment.analysis import analyze as analyze
    from increment.analysis import summarize as summarize
    from increment.cells import Decision as Decision
    from increment.design import Encouragement as Encouragement
    from increment.design import Interleaved as Interleaved
    from increment.design import Observational as Observational
    from increment.design import Randomized as Randomized
    from increment.design import Sequential as Sequential
    from increment.errors import IncrementError as IncrementError
    from increment.errors import InvalidArgument as InvalidArgument
    from increment.errors import InvalidData as InvalidData
    from increment.errors import InvalidDefinition as InvalidDefinition
    from increment.errors import OutOfRange as OutOfRange
    from increment.errors import StaleArtifact as StaleArtifact
    from increment.errors import Unsupported as Unsupported
    from increment.metrics import Metric as Metric
    from increment.metrics import conversion as conversion
    from increment.metrics import custom as custom
    from increment.metrics import funnel as funnel
    from increment.metrics import long_term as long_term
    from increment.metrics import mean as mean
    from increment.metrics import quantile as quantile
    from increment.metrics import ratio as ratio
    from increment.metrics import retention as retention
    from increment.observational import targeting as targeting
    from increment.planning import Baseline as Baseline
    from increment.planning import Plan as Plan
    from increment.planning import mde as mde
    from increment.planning import power as power
    from increment.planning import sample_size as sample_size
    from increment.result import Result as Result
    from increment.result import load as load
    from increment.spec import Spec as Spec
    from increment.store import Store as Store
    from increment.summary import Summary as Summary
    from increment.warehouse import measure as measure
    from increment.warehouse.exposures import Exposures as Exposures
    from increment.words import explain as explain

# Every public name -> its module, loaded at first use: NumPy and SciPy take most of a second.
_HOMES = {
    name: f"increment.{module}"
    for module, names in {
        "analysis": ("analyze", "summarize"),
        "cells": ("Decision",),
        "design": ("Encouragement", "Interleaved", "Observational", "Randomized", "Sequential"),
        "errors": ("IncrementError", "InvalidArgument", "InvalidData", "InvalidDefinition")
        + ("OutOfRange", "StaleArtifact", "Unsupported"),
        "metrics": ("Metric", "conversion", "custom", "funnel", "long_term", "mean", "quantile")
        + ("ratio", "retention"),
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
        raise AttributeError(_told(name) or f"module 'increment' has no attribute {name!r}")


def _told(name: str) -> str | None:
    """What to write in place of a name of 0.1; None for any other."""
    if name.startswith("_"):  # Python asks for the package's own files before it loads them
        return None
    from increment._moved import told

    return told(f"increment.{name}")


class _Removed:
    """Python asks this last, when no file has the name. `from increment import from_frame` and
    `import increment.estimators` end here, and a name of 0.1 is answered with what to write now.
    """

    @staticmethod
    def find_spec(name: str, path: object = None, target: object = None) -> None:
        package, _, rest = name.partition(".")
        if package == "increment" and rest and (text := _told(rest)):
            raise ImportError(text, name=name)


sys.meta_path.append(_Removed)


def __dir__() -> list[str]:
    return sorted([*_HOMES, *_units.NAMESPACES, "__version__"])
