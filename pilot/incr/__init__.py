"""incr: fixed-horizon A/B analysis of per-unit dataframes and warehouse tables, and planning."""

from incr.errors import (
    IncrError,
    InternalError,
    InvalidArgument,
    InvalidData,
    OutOfRange,
    Unsupported,
)
from incr.estimate import Estimate, Interval
from incr.frame import Summary, analyze, estimate, summarize
from incr.metrics import Metric, conversion, mean, ratio
from incr.moments import Moments
from incr.planning import Baseline, Plan, mde, power, sample_size
from incr.result import Result
from incr.warehouse import Experiment, count, occurred, total

__all__ = [
    "Baseline",
    "Estimate",
    "Experiment",
    "IncrError",
    "InternalError",
    "Interval",
    "InvalidArgument",
    "InvalidData",
    "Metric",
    "Moments",
    "OutOfRange",
    "Plan",
    "Result",
    "Summary",
    "Unsupported",
    "analyze",
    "conversion",
    "count",
    "estimate",
    "mde",
    "mean",
    "occurred",
    "power",
    "ratio",
    "sample_size",
    "summarize",
    "total",
]
