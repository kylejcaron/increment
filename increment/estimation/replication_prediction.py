"""Predict an independent new true effect under the Normal setting model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import hypot, nextafter, sqrt
from typing import Literal

from scipy.special import gammaincinv, ndtri

from increment.errors import InvalidRequestError
from increment.estimation.replication import _average, _bounds, q_upper

_PREDICTION_CRITICAL = nextafter(-float(ndtri(0.0125)), float("inf"))
_METHOD = "q_profile_bonferroni"


@dataclass(frozen=True, slots=True)
class PredictionFit:
    center: float
    variance_upper: float | None = None
    lower: float | None = None
    upper: float | None = None
    reason: Literal["numeric_range"] | None = None
    method: Literal["q_profile_bonferroni"] = _METHOD


@lru_cache(maxsize=64)
def _lower_q_critical(df: int) -> float:
    return 2.0 * float(gammaincinv(0.5 * df, 0.025))


def predict_new_effect(y: Sequence[float], se: Sequence[float]) -> PredictionFit:
    """Apply the conservative known-variance construction to the supplied SEs."""
    k = len(y)
    try:
        variance_upper = q_upper(y, se, critical=_lower_q_critical(k - 1))
    except InvalidRequestError as exc:
        if exc.code != "synthesis.numeric_range":
            raise
        return PredictionFit(center=_average(y), reason="numeric_range")
    center = _average(y)
    scale = hypot(sqrt(variance_upper) * sqrt(1.0 + 1.0 / k), *(error / k for error in se))
    lower, upper = _bounds(center, scale, _PREDICTION_CRITICAL)
    return PredictionFit(
        center=center,
        variance_upper=variance_upper,
        lower=lower,
        upper=upper,
        reason=None if lower is not None else "numeric_range",
    )
