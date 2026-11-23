"""Check assignment-time eligibility for predictions from a frozen external model."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TypeGuard

from increment.errors import InvalidRequestError, raiser, refusals

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "adjustment.predictions.invalid_model": (
            "Supply an identified model bundle, its training snapshot and training unit IDs, "
            "and timezone-aware training and freeze times in that order."
        ),
        "adjustment.predictions.invalid_assignment": (
            "Each assigned unit needs a nonempty string ID and a timezone-aware assignment time."
        ),
        "adjustment.predictions.duplicate_assignment": (
            "Unit {unit_id!r} occurs more than once in the assigned roster."
        ),
        "adjustment.predictions.invalid_id": "Each prediction needs a nonempty string unit ID.",
        "adjustment.predictions.duplicate_prediction": (
            "Unit {unit_id!r} has more than one prediction. Supply just the frozen value."
        ),
        "adjustment.predictions.training_overlap": (
            "Unit {unit_id!r} was used to train the model. Use independently trained predictions."
        ),
        "adjustment.predictions.roster_mismatch": (
            "The predictions must cover exactly the nonempty roster of assigned units."
        ),
        "adjustment.predictions.model_mismatch": (
            "The prediction for {unit_id!r} comes from a different bundle. "
            "Use the same model, preprocessing and missing-feature handling."
        ),
        "adjustment.predictions.invalid_chronology": (
            "Prediction {unit_id!r} needs timezone-aware times. Measure the features, "
            "make them available, and freeze the model before computing the prediction."
        ),
        "adjustment.predictions.feature_after_assignment": (
            "Unit {unit_id!r} has features that were not available before assignment. "
            "Use only data known before assignment."
        ),
        "adjustment.predictions.model_after_assignment": (
            "The prediction model was not frozen before unit {unit_id!r} was assigned."
        ),
        "adjustment.predictions.late_scoring": (
            "Unit {unit_id!r} was scored after assignment. Use the original frozen model "
            "and immutable, historically available features, or supply a pre-assignment score."
        ),
    },
)
_raise = raiser(_REFUSALS)
_EPOCH_ORDINAL = datetime(1970, 1, 1, tzinfo=UTC).toordinal()


@dataclass(frozen=True, slots=True)
class PredictionProvenance:
    """One frozen model, preprocessing and fallback bundle and its independent training sample."""

    bundle_id: str
    training_data_id: str
    training_unit_ids: frozenset[str]
    trained_through: datetime
    frozen_at: datetime
    immutable_features: bool = False


@dataclass(frozen=True, slots=True)
class FrozenPrediction[T]:
    """One unit's value from a named bundle and the latest times of its input features."""

    unit_id: str
    bundle_id: str
    feature_at: datetime
    feature_available_at: datetime
    computed_at: datetime
    value: T


def _text(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value)


def _aware(value: object) -> TypeGuard[datetime]:
    return (
        isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() is not None
    )


def _validate_model(model: PredictionProvenance) -> datetime:
    if (
        not _text(model.bundle_id)
        or not _text(model.training_data_id)
        or not model.training_unit_ids
        or not all(_text(key) for key in model.training_unit_ids)
        or not _aware(model.trained_through)
        or not _aware(model.frozen_at)
    ):
        _raise("adjustment.predictions.invalid_model")
    frozen = model.frozen_at.astimezone(UTC)
    if model.trained_through.astimezone(UTC) > frozen:
        _raise("adjustment.predictions.invalid_model")
    return frozen


def _at_or_after(time: datetime, assignment: datetime | int) -> bool:
    if isinstance(assignment, datetime):
        return time >= assignment
    seconds = (time.toordinal() - _EPOCH_ORDINAL) * 86_400
    seconds += time.hour * 3_600 + time.minute * 60 + time.second
    # pandas.Timestamp carries an extra remainder beyond datetime.microsecond.
    nanoseconds = time.microsecond * 1_000 + getattr(time, "nanosecond", 0)
    return seconds * 1_000_000_000 + nanoseconds >= assignment


def _verify_prediction[T](
    prediction: FrozenPrediction[T],
    assigned_at: datetime | int,
    model: PredictionProvenance,
    frozen: datetime,
) -> None:
    key = prediction.unit_id
    if prediction.bundle_id != model.bundle_id:
        _raise("adjustment.predictions.model_mismatch", unit_id=key)
    measured, available, computed = (
        prediction.feature_at,
        prediction.feature_available_at,
        prediction.computed_at,
    )
    if not all(_aware(time) for time in (measured, available, computed)):
        _raise("adjustment.predictions.invalid_chronology", unit_id=key)
    measured, available, computed = (
        measured.astimezone(UTC),
        available.astimezone(UTC),
        computed.astimezone(UTC),
    )
    if not measured <= available <= computed or frozen > computed:
        _raise("adjustment.predictions.invalid_chronology", unit_id=key)
    if isinstance(assigned_at, datetime):
        assigned_at = assigned_at.astimezone(UTC)
    if _at_or_after(available, assigned_at):
        _raise("adjustment.predictions.feature_after_assignment", unit_id=key)
    if _at_or_after(frozen, assigned_at):
        _raise("adjustment.predictions.model_after_assignment", unit_id=key)
    if not model.immutable_features and _at_or_after(computed, assigned_at):
        _raise("adjustment.predictions.late_scoring", unit_id=key)


def _admitted_values[T](
    assignments: Iterable[tuple[object, object]],
    predictions: Sequence[FrozenPrediction[T]],
    model: PredictionProvenance,
    *,
    assignment_in_epoch_ns: bool = False,
) -> list[T]:
    frozen = _validate_model(model)
    by_unit: dict[str, FrozenPrediction[T]] = {}
    for prediction in predictions:
        key = prediction.unit_id
        if not _text(key):
            _raise("adjustment.predictions.invalid_id")
        if key in by_unit:
            _raise("adjustment.predictions.duplicate_prediction", unit_id=key)
        by_unit[key] = prediction
    values = []
    seen: set[str] = set()
    for unit, assigned_at in assignments:
        if not _text(unit):
            _raise("adjustment.predictions.invalid_assignment")
        if assignment_in_epoch_ns:
            if not isinstance(assigned_at, int):
                _raise("adjustment.predictions.invalid_assignment")
        elif not _aware(assigned_at):
            _raise("adjustment.predictions.invalid_assignment")
        if unit in seen:
            _raise("adjustment.predictions.duplicate_assignment", unit_id=unit)
        seen.add(unit)
        if unit in model.training_unit_ids:
            _raise("adjustment.predictions.training_overlap", unit_id=unit)
        prediction = by_unit.get(unit)
        if prediction is None:
            _raise("adjustment.predictions.roster_mismatch")
        _verify_prediction(prediction, assigned_at, model, frozen)
        values.append(prediction.value)
    if not values or len(values) != len(by_unit):
        _raise("adjustment.predictions.roster_mismatch")
    return values
