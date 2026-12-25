"""incr: compare the arms of an experiment, from dataframes, summaries and warehouse tables."""

from incr import _units
from incr.design import Encouragement, Observational, Randomized, Sequential
from incr.errors import (
    IncrError,
    InternalError,
    InvalidArgument,
    InvalidData,
    InvalidDefinition,
    OutOfRange,
    StaleArtifact,
    Unsupported,
)
from incr.estimate import Estimate, Interval
from incr.frame import Summary, analyze, estimate, summarize
from incr.metrics import Metric, conversion, custom, mean, quantile, ratio, retention
from incr.moments import Moments
from incr.planning import Baseline, Plan, mde, power, sample_size
from incr.result import Result
from incr.spec import Spec, load
from incr.warehouse import Experiment, count, occurred, total

__all__ = [
    "Baseline",
    "Encouragement",
    "Estimate",
    "Experiment",
    "IncrError",
    "InternalError",
    "Interval",
    "InvalidArgument",
    "InvalidData",
    "InvalidDefinition",
    "Metric",
    "Moments",
    "Observational",
    "OutOfRange",
    "Plan",
    "Randomized",
    "Result",
    "Sequential",
    "Spec",
    "StaleArtifact",
    "Summary",
    "Unsupported",
    "analyze",
    "conversion",
    "count",
    "custom",
    "estimate",
    "load",
    "mde",
    "mean",
    "occurred",
    "power",
    "quantile",
    "ratio",
    "retention",
    "sample_size",
    "summarize",
    "total",
]


def __getattr__(name: str) -> object:
    """A unit's namespace, such as `incr.switchback`, loaded at first use."""
    if name in _units.NAMESPACES:
        return _units.namespace(name)
    raise AttributeError(f"module 'incr' has no attribute {name!r}")
