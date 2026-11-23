"""Predictions are checked against the actual analyzed assignments before CUPED."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import narwhals as nw
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from increment import Method, MetricSpec, from_frame, run
from increment.errors import CodedError
from increment.estimators import FrozenPrediction, PredictionProvenance, admit_predictions

_ASSIGNMENT = datetime(2025, 1, 10, tzinfo=UTC)
_PRE = _ASSIGNMENT - timedelta(days=1)
_POST = _ASSIGNMENT + timedelta(days=1)
_MODEL = PredictionProvenance(
    bundle_id="pipeline-v1",
    training_data_id="training-snapshot-v1",
    training_unit_ids=frozenset({"training-1", "training-2"}),
    trained_through=_ASSIGNMENT - timedelta(days=3),
    frozen_at=_ASSIGNMENT - timedelta(days=2),
    immutable_features=True,
)
_IDS = tuple(f"u{i}" for i in range(8))
_SCORES = (2.0, 5.0, 6.0, 8.0, 3.0, 4.0, 7.0, 10.0)


def _predictions():
    return [
        FrozenPrediction(uid, _MODEL.bundle_id, _PRE, _PRE, _POST, value)
        for uid, value in zip(_IDS, _SCORES, strict=True)
    ]


def _frame():
    return pl.DataFrame(
        {
            "uid": _IDS,
            "assigned": [_ASSIGNMENT] * 8,
            "arm": ["C"] * 4 + ["T"] * 4,
            "revenue": (12.0, 17.0, 25.0, 30.0, 18.0, 25.0, 37.0, 40.0),
            "visits": (2.0, 3.0, 2.0, 4.0, 3.0, 4.0, 3.0, 5.0),
        }
    )


def _attach(frame, predictions, *, model=_MODEL):
    return admit_predictions(frame, predictions, model=model, unit="uid", assigned_at="assigned")


def _readouts(frame):
    adjustment = Method.cuped(covariates="predicted_outcome")
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="uid",
        group="arm",
        control="C",
        metrics=[
            MetricSpec(name="revenue", decision_method=adjustment),
            MetricSpec(
                name="per_visit",
                type="ratio",
                numerator="revenue",
                denominator="visits",
                decision_method=adjustment,
            ),
        ],
    )
    with reader:
        return run(experiment, reader).readout()


def test_checked_assignment_join_matches_native_mean_and_ratio_cuped():
    raw = _frame()
    attached = _attach(raw, _predictions()[::-1])
    assert isinstance(attached, pl.DataFrame)
    assert attached["uid"].to_list() == list(_IDS)
    assert attached["predicted_outcome"].to_list() == list(_SCORES)
    independent = raw.with_columns(pl.Series("predicted_outcome", _SCORES))
    rows = _readouts(attached)
    reference = _readouts(independent)
    assert {row.metric for row in rows} == {"revenue", "per_visit"}
    for actual, expected in zip(rows, reference, strict=True):
        assert actual.abs_diff is not None and actual.abs_se is not None
        assert actual.abs_diff == pytest.approx(expected.abs_diff)
        assert actual.abs_se == pytest.approx(expected.abs_se)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"feature_available_at": _POST}, "feature_after_assignment"),
        ({"bundle_id": "different-model"}, "model_mismatch"),
    ],
)
def test_prediction_chronology_and_original_model_are_checked(change, code):
    predictions = _predictions()
    predictions[0] = replace(predictions[0], **change)
    with pytest.raises(CodedError) as exc:
        _attach(_frame(), predictions)
    assert exc.value.code == f"adjustment.predictions.{code}"


@pytest.mark.parametrize(
    ("backend", "available_ns", "computed_ns", "refusal"),
    [
        ("pandas", 0, 0, None),
        ("pyarrow", 0, 0, None),
        ("polars", 0, 0, None),
        ("polars", 2, 2, "feature_after_assignment"),
        ("polars", 3, 3, "feature_after_assignment"),
        ("polars", 0, 2, "late_scoring"),
        ("polars", 0, 3, "late_scoring"),
    ],
)
def test_prediction_admission_checks_nanosecond_boundaries(
    backend: str, available_ns: int, computed_ns: int, refusal: str | None
) -> None:
    before = pd.Timestamp("2025-04-05T00:00:00.000000500Z")
    available = before + pd.Timedelta(available_ns, unit="ns")
    computed = before + pd.Timedelta(computed_ns, unit="ns")
    assert isinstance(before, datetime)
    assert isinstance(available, datetime)
    assert isinstance(computed, datetime)
    table = pa.table(
        {
            "uid": [_IDS[0]],
            "assigned": pa.array([before.value + 2], type=pa.timestamp("ns", tz="UTC")),
        }
    )
    if backend == "pandas":
        frame = table.to_pandas()
    elif backend == "polars":
        frame = pl.from_arrow(table)
    else:
        frame = table
    prediction = FrozenPrediction(
        _IDS[0],
        _MODEL.bundle_id,
        before,
        available,
        computed,
        2.0,
    )
    model = replace(_MODEL, immutable_features=False)
    if refusal is None:
        result = nw.from_native(_attach(frame, [prediction], model=model), eager_only=True)
        assert result["predicted_outcome"].to_list() == [2.0]
    else:
        with pytest.raises(CodedError) as exc:
            _attach(frame, [prediction], model=model)
        assert exc.value.code == f"adjustment.predictions.{refusal}"


def test_fall_back_hour_does_not_make_a_late_feature_look_early():
    eastern = ZoneInfo("America/New_York")
    first_130 = datetime(2025, 11, 2, 1, 30, tzinfo=eastern, fold=0)
    second_115 = datetime(2025, 11, 2, 1, 15, tzinfo=eastern, fold=1)
    frame = _frame().with_columns(pl.lit(first_130).alias("assigned"))
    predictions = _predictions()
    predictions[0] = replace(
        predictions[0],
        feature_at=second_115,
        feature_available_at=second_115,
        computed_at=datetime(2025, 11, 2, 2, tzinfo=eastern),
    )
    with pytest.raises(CodedError) as exc:
        _attach(frame, predictions)
    assert exc.value.code == "adjustment.predictions.feature_after_assignment"


def test_later_scoring_requires_immutable_historical_features():
    with pytest.raises(CodedError) as exc:
        _attach(_frame(), _predictions(), model=replace(_MODEL, immutable_features=False))
    assert exc.value.code == "adjustment.predictions.late_scoring"


def test_historical_features_do_not_allow_a_model_frozen_at_assignment():
    with pytest.raises(CodedError) as exc:
        _attach(_frame(), _predictions(), model=replace(_MODEL, frozen_at=_ASSIGNMENT))
    assert exc.value.code == "adjustment.predictions.model_after_assignment"


def test_training_units_cannot_appear_in_analysis():
    model = replace(_MODEL, training_unit_ids=_MODEL.training_unit_ids | {_IDS[0]})
    with pytest.raises(CodedError) as exc:
        _attach(_frame(), _predictions(), model=model)
    assert exc.value.code == "adjustment.predictions.training_overlap"


def test_predictions_cannot_hide_an_unscored_analysis_unit():
    with pytest.raises(CodedError) as exc:
        _attach(_frame(), _predictions()[:-1])
    assert exc.value.code == "adjustment.predictions.roster_mismatch"


def test_repeated_assigned_units_are_not_joined_twice():
    frame = pl.concat([_frame(), _frame().head(1)])
    with pytest.raises(CodedError) as exc:
        _attach(frame, _predictions())
    assert exc.value.code == "adjustment.predictions.duplicate_assignment"


def test_missing_pandas_assignment_time_has_a_coded_refusal():
    frame = pd.DataFrame({"uid": [_IDS[0]], "assigned": pd.Series([pd.NaT])})
    with pytest.raises(CodedError) as exc:
        _attach(frame, _predictions()[:1])
    assert exc.value.code == "adjustment.predictions.invalid_assignment"
