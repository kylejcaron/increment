"""Quantiles of a continuous distribution from its log tail probability."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite, log

from scipy.optimize import brentq

_RESIDUAL = 1.6e-8


def invert_tail(
    log_tail: Callable[[float, float], float],
    *,
    tail_probability: float,
    width: float,
    scale: float,
    tolerance: float,
) -> float:
    """Return ``scale * x`` where ``log_tail(x, level)`` equals ``log(tail_probability)``.

    ``log_tail`` is monotone in ``x``, which is in units of ``scale``; its second
    argument is the target level, for callers that can stop integrating early. The
    bracket ``[-width, width]`` doubles until it holds the root.
    """
    level = log(tail_probability)

    def difference(x: float) -> float:
        return log_tail(x, level) - level

    for _ in range(20):
        at_lower, at_upper = difference(-width), difference(width)
        if min(at_lower, at_upper) <= 0 <= max(at_lower, at_upper):
            root = brentq(difference, -width, width, xtol=tolerance, maxiter=1200)
            quantile = root * scale
            if isfinite(quantile) and abs(difference(root)) <= _RESIDUAL:
                return quantile
            break
        width *= 2
    raise ArithmeticError("Cannot resolve requested quantile in effect units")
