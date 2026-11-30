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
from increment.artifacts import SourceSnapshotEvidence
from increment.estimators import MixturePrior, Normal, RelativeLiftPrior, StudentTPrior
from increment.frame import IntoDataFrame
from increment.historical_prior import ExperimentEffect, fit_treatment_effect_prior
from increment.query.artifact_contract import ArtifactStore
from increment.results import AnalysisEnvelope
from increment.semantics.artifact import ArtifactContext, UnitDayArtifactRef
from increment.semantics.unit_cycle import UnitCycleReference
from increment.switchback import SwitchbackAssignment
from increment.synthesis import (
    Member,
    Replication,
    ReplicationSet,
    SynthesisResult,
    capture,
    synthesize,
)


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
    from_definitions(path)
    from_definitions(
        path,
        experiment_name="experiment",
        backend="duckdb",
        store="none",
        on_mixed_assignment="exclude",
        source_snapshot_evidence=evidence,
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


def learned_prior_calls(frame: IntoDataFrame, history: Sequence[ExperimentEffect]) -> None:
    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    for fit in (
        fit_treatment_effect_prior(history, prior_scale=0.12),
        fit_treatment_effect_prior(history, prior_scale=0.12, effect_distribution="student_t"),
    ):
        prior = fit.as_relative_lift_prior(
            experiment_id="east", metric="value", treatment="treatment", control="control"
        )
        from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            experiment_id="east",
            design=design,
            metrics=[MetricSpec(name="value", prior=prior)],
        )
        # The target is keyword-only, so arms cannot be swapped by position.
        fit.as_relative_lift_prior("east", "value", "treatment", "control")  # ty: ignore[too-many-positional-arguments, missing-argument]


def synthesis_calls(
    roster: ReplicationSet, envelopes: Mapping[str, AnalysisEnvelope]
) -> tuple[float | None, float | None, float | None]:
    records: list[Replication] = []
    for member in roster.members:
        slot: Member = member
        record = capture(slot, envelopes[slot.experiment_id], scale=roster.scale)
        records.append(Replication.from_json(record.to_json()))
    result: SynthesisResult = synthesize(roster, records)
    replayed = SynthesisResult.from_json(result.to_json())
    return replayed.mean.point, replayed.mean.lower, replayed.prediction.lower
