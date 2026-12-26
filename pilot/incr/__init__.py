"""incr: compare the arms of an experiment, from a dataframe or a summary of one."""

from importlib import import_module
from typing import TYPE_CHECKING

from incr import _units

__version__ = "0.1.dev0"  # also what a saved file says wrote it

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
    "Baseline": "incr.planning",
    "Decision": "incr.cells",
    "Encouragement": "incr.design",
    "IncrError": "incr.errors",
    "InvalidArgument": "incr.errors",
    "InvalidData": "incr.errors",
    "InvalidDefinition": "incr.errors",
    "Metric": "incr.metrics",
    "Observational": "incr.design",
    "OutOfRange": "incr.errors",
    "Plan": "incr.planning",
    "Randomized": "incr.design",
    "Result": "incr.result",
    "Sequential": "incr.design",
    "Spec": "incr.spec",
    "StaleArtifact": "incr.errors",
    "Summary": "incr.summary",
    "Unsupported": "incr.errors",
    "analyze": "incr.analysis",
    "conversion": "incr.metrics",
    "custom": "incr.metrics",
    "explain": "incr.words",
    "load": "incr.result",
    "mde": "incr.planning",
    "mean": "incr.metrics",
    "power": "incr.planning",
    "quantile": "incr.metrics",
    "ratio": "incr.metrics",
    "retention": "incr.metrics",
    "sample_size": "incr.planning",
    "summarize": "incr.analysis",
    **_units.NAMES,
}

__all__ = list(_HOMES)


if not TYPE_CHECKING:  # a type checker that saw this would accept every misspelt name

    def __getattr__(name: str) -> object:
        """A public name, or a unit's namespace such as `incr.switchback`, loaded at first use."""
        if name in _HOMES:
            globals()[name] = found = getattr(import_module(_HOMES[name]), name)
            return found
        if name in _units.NAMESPACES:
            return _units.namespace(name)
        raise AttributeError(f"module 'incr' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*_HOMES, *_units.NAMESPACES, "__version__"])
