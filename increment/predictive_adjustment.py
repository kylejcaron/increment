"""Attach verified external predictions to the assigned unit-summary frame."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import TYPE_CHECKING

import narwhals as nw

from increment._prediction_provenance import (
    FrozenPrediction as FrozenPrediction,
)
from increment._prediction_provenance import (
    PredictionProvenance as PredictionProvenance,
)
from increment._prediction_provenance import _admitted_values
from increment.errors import InvalidRequestError, raiser, refusals

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "adjustment.predictions.frame_columns": (
            "Supply distinct existing unit and assignment-time columns and a new prediction column."
        ),
        "adjustment.predictions.invalid_score": "Supply a finite number for every prediction.",
    },
)
_raise = raiser(_REFUSALS)


def admit_predictions[FrameT: "IntoDataFrame"](
    frame: FrameT,
    predictions: Sequence[FrozenPrediction[float]],
    *,
    model: PredictionProvenance,
    unit: str,
    assigned_at: str,
    score: str = "predicted_outcome",
) -> FrameT:
    """Add verified scores without changing the frame's assigned roster or row order.

    Args:
        frame: The actual unit-summary frame, with one row per assigned unit.
        predictions: A frozen score for each unit, matched by the exact unit ID.
        model: Identity, training sample and freeze date of the external model bundle.
        unit: The unit ID column used in the native analysis.
        assigned_at: The timezone-aware assignment timestamp column.
        score: The name of the new score column to use as a CUPED covariate.

    Returns:
        FrameT: The original rows with the checked score column in the same dataframe backend.
    """
    data = nw.from_native(frame, eager_only=True)
    if (
        unit == assigned_at
        or unit not in data.columns
        or assigned_at not in data.columns
        or not score
        or score in data.columns
    ):
        _raise("adjustment.predictions.frame_columns")
    native = data.implementation
    dtype = data[assigned_at].dtype if native.is_polars() or native.is_pyarrow() else None
    assignment_in_epoch_ns = (
        isinstance(dtype, nw.Datetime) and dtype.time_unit == "ns" and dtype.time_zone is not None
    )
    assignment = nw.col(assigned_at)
    if assignment_in_epoch_ns:
        # Native row conversion can truncate nanoseconds or require pandas.
        assignment = assignment.dt.timestamp("ns")
    values = _admitted_values(
        data.select(unit, assignment).iter_rows(),
        predictions,
        model,
        assignment_in_epoch_ns=assignment_in_epoch_ns,
    )
    try:
        finite = all(isfinite(value) for value in values)
    except (TypeError, OverflowError):
        finite = False
    if not finite:
        _raise("adjustment.predictions.invalid_score")
    column = nw.new_series(score, values, dtype=nw.Float64, backend=data.implementation)
    return data.with_columns(column).to_native()
