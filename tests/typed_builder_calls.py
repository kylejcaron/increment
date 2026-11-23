"""Static caller contracts for source-specific builder options."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from os import PathLike

from increment import (
    AnalysisPlan,
    MetricSpec,
    Randomized,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
)
from increment._binding import ExperimentReader
from increment.artifacts import SourceSnapshotEvidence
from increment.estimators import MixturePrior, Normal, RelativeLiftPrior, StudentTPrior
from increment.frame import IntoDataFrame
from increment.kernel.experiment import Experiment
from increment.overlap import InteractionHistory, InteractionTable, prepare_interactions
from increment.query.artifact_contract import ArtifactStore
from increment.semantics.artifact import ArtifactContext, UnitDayArtifactRef
from increment.semantics.unit_cycle import UnitCycleReference
from increment.switchback import SwitchbackAssignment


def frame_calls(frame: IntoDataFrame, design: Randomized, plan: AnalysisPlan) -> None:
    from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        metrics={"value": "mean"},
        experiment_id="summary",
        design=design,
        plan=plan,
        uptake="uptake",
        on_unassigned="exclude",
        cluster="cluster",
        intervention_grain="cluster",
        exposure_date="exposure",
        breakouts=["country"],
    )
    from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        control="control",
        metrics={"value": "mean"},
        experiment_id="panel",
        plan=plan,
        uptake="uptake",
        exposure_date="exposure",
        observation_end=dt.date(2025, 1, 2),
        breakouts=["country"],
        on_unassigned="exclude",
        cluster="cluster",
    )
    from_frame(
        frame, shape="summary", unit="unit", group="arm", control="control", metrics=["value"]
    )
    from_frame(
        frame, shape="panel", unit="unit", group="arm", date="day", design=design, metrics=["value"]
    )
    from_frame(
        frame,
        shape="summary",  # ty: ignore[invalid-argument-type]
        unit="unit",
        group="arm",
        control="control",
        metrics=["value"],
        date="day",
    )
    from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=["value"],
        observation_end=2,
    )  # ty: ignore[no-matching-overload]
    from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        control="control",
        metrics=["value"],
        intervention_grain="cluster",
    )  # ty: ignore[no-matching-overload]
    from_frame(frame, shape="panel", unit="unit", group="arm", control="control", metrics=["value"])  # ty: ignore[invalid-argument-type]


def retained_calls(
    frame: IntoDataFrame,
    rows: Sequence[Mapping[str, object]],
    store: ArtifactStore,
    ref: UnitDayArtifactRef,
    context: ArtifactContext,
    design: Randomized,
    assignment: SwitchbackAssignment,
    references: Mapping[str, UnitCycleReference],
    plan: AnalysisPlan,
) -> None:
    from_unit_day_artifact(store, ref, expected_context=context, verification="lazy_digest")
    from_moments(
        rows, metrics={"value": "mean"}, control="control", experiment_id="moments", plan=plan
    )
    from_moments(rows, metrics={"value": "mean"}, design=design)
    from_switchback_frame(
        frame,
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics={"value": "mean"},
        identification=design,
        assignment=assignment,
        experiment_id="switchback",
        plan=plan,
        contrast_references=references,
    )
    from_unit_day_artifact(store, ref, expected_context=context, verification="eager")  # ty: ignore[invalid-argument-type]
    from_moments(rows, metrics={"value": "mean"}, date="day")  # ty: ignore[unknown-argument]
    from_switchback_frame(
        frame,
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=["value"],
        identification=design,
        assignment=assignment,
        control="control",  # ty: ignore[unknown-argument]
    )


def definitions_calls(path: str | PathLike[str], evidence: SourceSnapshotEvidence) -> None:
    from_definitions(path, catalog_path=path)
    from_definitions(
        path,
        experiment_name="experiment",
        backend="duckdb",
        store="none",
        on_mixed_assignment="exclude",
        source_snapshot_evidence=evidence,
        catalog_path="cache/experiment-catalog.json",
    )
    from_definitions(path, store="invalid")  # ty: ignore[invalid-argument-type]


def relative_prior_calls(frame: IntoDataFrame) -> None:
    for distribution in (
        Normal(mu=0.0, sigma=0.1),
        StudentTPrior(nu=4.0, scale=0.1),
        MixturePrior(weights=(1.0,), means=(0.0,), sigmas=(0.1,)),
    ):
        from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[MetricSpec(name="value", prior=RelativeLiftPrior(distribution=distribution))],
        )


def interaction_calls(
    experiment: Experiment, reader: ExperimentReader, cutoff: dt.datetime
) -> None:
    records = InteractionTable(("experiments", "main", "records"), cutoff)
    history = InteractionHistory(
        source_id="shared-assignments",
        unit_namespace="account",
        eligibility=records,
        decisions=records,
        deliveries=records,
        archives=records,
    )
    prepare_interactions(
        experiment, reader, history=history, cutoff=cutoff, combinations=(("A", "B", "C", "D"),)
    )
    prepare_interactions(experiment, reader, history="records", cutoff=cutoff)  # ty: ignore[invalid-argument-type]
    prepare_interactions(
        experiment,
        reader,
        history=history,
        cutoff=cutoff,
        combinations=("A", "B", "C"),  # ty: ignore[invalid-argument-type]
    )
