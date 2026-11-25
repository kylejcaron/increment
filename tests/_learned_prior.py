"""Live report rows that use, or withhold, a prior learned from past experiments.

Every row comes from `run()` on a registered two-arm experiment, 200 units per arm, so
tests read the learned posterior the ordinary report produces rather than a hand-built row.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any, Literal

import polars as pl
import pytest

from increment import from_frame, from_moments, run
from increment._literals import PreferredDirection
from increment.estimation.priors import RelativeLiftPrior
from increment.frame import MetricSpec
from increment.historical_prior import (
    ExperimentEffect,
    HistoricalPrior,
    fit_treatment_effect_prior,
)
from increment.results import LiftEstimate
from increment.semantics.design import Randomized

Family = Literal["normal", "student_t"]
EXPERIMENT_ID = "checkout-7"
DESIGN = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
HISTORY = (
    ExperimentEffect("checkout-1", -0.03, 0.018),
    ExperimentEffect("checkout-2", 0.04, 0.035),
    ExperimentEffect("checkout-3", 0.105, 0.08),
)
PRIOR_SCALE = 0.12


@cache
def fitted(family: Family) -> HistoricalPrior:
    return fit_treatment_effect_prior(HISTORY, prior_scale=PRIOR_SCALE, effect_distribution=family)


def learned_prior(family: Family = "normal", metric: str = "value") -> RelativeLiftPrior:
    return fitted(family).as_relative_lift_prior(
        experiment_id=EXPERIMENT_ID, metric=metric, treatment="treatment", control="control"
    )


def outcome_frame(*, treatment_missing: int = 0, treated_shift: float = 0.6) -> pl.DataFrame:
    """``value`` and ``other`` for 200 units per arm; ``value`` is missing for the first
    *treatment_missing* treated units."""
    rows = [
        {
            "unit": f"{arm}-{i:03d}",
            "arm": arm,
            "value": None
            if arm == "treatment" and i < treatment_missing
            else float(i % 7) + 1.0 + (treated_shift if arm == "treatment" else 0.0),
            "other": float(i % 5) + (0.2 if arm == "treatment" else 0.0),
        }
        for arm in ("control", "treatment")
        for i in range(200)
    ]
    return pl.DataFrame(
        rows, schema={"unit": pl.String, "arm": pl.String, "value": pl.Float64, "other": pl.Float64}
    )


def value_metrics(
    prior: RelativeLiftPrior | None, *, preferred_direction: PreferredDirection | None = None
) -> list[MetricSpec]:
    return [
        MetricSpec(
            name="value", missing="skip", prior=prior, preferred_direction=preferred_direction
        ),
        MetricSpec(name="other"),
    ]


def frame_report(frame: pl.DataFrame, metrics: list[MetricSpec]) -> dict[str, LiftEstimate]:
    """Each metric's decision row from a frame whose units are the assignment record."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        experiment, reader = from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            experiment_id=EXPERIMENT_ID,
            design=DESIGN,
            metrics=metrics,
        )
        with reader:
            return _rows(run(experiment, reader).readout())


def moments_report(
    directory: Path, frame: pl.DataFrame, metrics: list[MetricSpec]
) -> dict[str, LiftEstimate]:
    """Each metric's decision row from the frame's exported moments, without the assigned-unit
    counts that would show which units each measurement includes."""
    import pyarrow.parquet as pq

    from increment.sources import ASSIGNMENT_COUNTS_FIELD
    from increment.workflows import export_moments

    path = directory / "moments.parquet"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        experiment, reader = from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            experiment_id=EXPERIMENT_ID,
            design=DESIGN,
            metrics=[metric.model_copy(update={"prior": None}) for metric in metrics],
        )
        export_moments(experiment, reader, path)
        rows = [
            {key: value for key, value in row.items() if key != ASSIGNMENT_COUNTS_FIELD}
            for row in pq.read_table(path).to_pylist()
        ]
        experiment, reader = from_moments(
            rows,
            metrics=[metric.model_copy(update={"type": "mean"}) for metric in metrics],
            design=DESIGN,
            experiment_id=EXPERIMENT_ID,
        )
        with reader:
            return _rows(run(experiment, reader).readout())


def _rows(readout: Iterable[object]) -> dict[str, LiftEstimate]:
    items = list(readout)
    rows = [row for row in items if isinstance(row, LiftEstimate)]
    assert len(rows) == len(items)
    return {row.metric: row for row in rows}


def sampling_fields(row: LiftEstimate) -> dict[str, object]:
    """Everything a row reports except its posterior and the snapshot the prior is part of."""
    return row.model_dump(
        mode="json",
        exclude={
            name
            for name in type(row).model_fields
            if name.startswith("posterior_") or name in {"prior_spec", "source_snapshot_id"}
        },
    )


def overflow_checked_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every error-checked integral of the learned posterior raise OverflowError, as an
    unresolvable integration does; its unchecked quantile search still runs."""
    from increment.estimation import _historical_relative

    ratio = _historical_relative._Density.ratio

    def overflow(
        density: Any, lower: float, upper: float, power: int, *, checked: bool = True
    ) -> Any:
        if checked:
            raise OverflowError("forced integration overflow")
        return ratio(density, lower, upper, power, checked=checked)

    monkeypatch.setattr(_historical_relative._Density, "ratio", overflow)
