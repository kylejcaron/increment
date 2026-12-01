"""Sequential enrollment counts follow the capture horizon, not later assignments."""

from datetime import date, timedelta

import pandas as pd
import pytest

from increment import from_frame, workflows
from increment.frame import MetricSpec
from increment.semantics.design import Randomized
from tests.analysis_factory import view_readout
from tests.test_sequential_public_sources import _plan


def _iso_day(offset):
    return (date(2025, 1, 1) + timedelta(days=offset)).isoformat()


def _enrollment_frame(cohorts):
    """One row per unit; each cohort is (arm, count, outcome, exposure day)."""
    rows = []
    for arm, count, outcome, offset in cohorts:
        for _ in range(count):
            rows.append(
                {
                    "unit": f"u{len(rows):05d}",
                    "arm": arm,
                    "outcome": outcome,
                    "day": _iso_day(offset),
                    "exposed": _iso_day(offset),
                }
            )
    return pd.DataFrame(rows)


def _enrollment_analysis(frame, *, window_days):
    specs = [MetricSpec(name="outcome", type="conversion", window_days=window_days)]
    design = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
    )
    plan = _plan(specs, "bernoulli", date="day", exposure_date="exposed", design=design)
    return from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        design=design,
        observation_end=_iso_day(2),
    )


def _integrity_status(analysis):
    rows = view_readout(*analysis)
    return next(iter(rows.metadata.scope.by_source.values())).integrity[0].status


def test_later_controls_leave_day_one_counts_and_integrity_unchanged():
    base = [("control", 32, 0, 0), ("treatment", 160, 1, 0)]
    for later in ([], [("control", 128, 0, 2)]):
        analysis = _enrollment_analysis(_enrollment_frame([*base, *later]), window_days=1)
        snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=_iso_day(0))
        assert snapshot.assignment_counts == {"control": 32, "treatment": 160}
        assert _integrity_status(analysis) == "failed"


def test_later_treatment_cannot_block_a_balanced_capture():
    cohorts = [("control", 96, 0, 0), ("treatment", 96, 1, 0), ("treatment", 128, 1, 2)]
    analysis = _enrollment_analysis(_enrollment_frame(cohorts), window_days=1)
    snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=_iso_day(0))
    assert snapshot.assignment_counts == {"control": 96, "treatment": 96}
    assert _integrity_status(analysis) != "failed"


def test_enrolled_units_count_before_their_outcome_window_closes():
    cohorts = [("control", 32, 0, 0), ("treatment", 160, 1, 0)]
    analysis = _enrollment_analysis(_enrollment_frame(cohorts), window_days=3)
    snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=_iso_day(0))
    assert snapshot.assignment_counts == {"control": 32, "treatment": 160}
    assert len(snapshot.records) == 0


def test_later_capture_counts_units_enrolled_by_its_horizon():
    cohorts = [("control", 32, 0, 0), ("treatment", 160, 1, 0), ("control", 128, 0, 2)]
    analysis = _enrollment_analysis(_enrollment_frame(cohorts), window_days=1)
    snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=_iso_day(2))
    assert snapshot.assignment_counts == {"control": 160, "treatment": 160}


def test_native_enrollment_counts_follow_the_capture_horizon():
    """Units first exposed after the horizon are not enrolled at it."""
    import pandas as pd

    from tests.analysis_factory import make_binding
    from tests.test_sequential_public_sources import _native_inputs

    connection, defs, design = _native_inputs("bernoulli")
    try:
        enrolled = connection.table("enrolled").execute()
        index = enrolled["unit_id"].str[:8].astype(int)
        late = index >= 48  # the second half of the fixture's control/treatment pairs
        enrolled.loc[late, "ts"] = pd.Timestamp("2025-01-17", tz="UTC")
        connection.create_table("enrolled", enrolled, overwrite=True)
        analysis = make_binding(connection, defs, experiment=defs.experiments[0], design=design)
        snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=date(2025, 1, 16))
        assert snapshot.assignment_counts == {"control": 48, "treatment": 48}
    finally:
        connection.disconnect()


def test_artifact_enrollment_counts_follow_the_capture_horizon():
    """An adopted artifact counts units first exposed by the horizon, as native capture does."""
    import pandas as pd

    from increment import from_unit_day_artifact
    from increment.artifacts import publish_unit_day_artifact
    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore
    from tests.analysis_factory import make_binding
    from tests.test_sequential_public_sources import _native_inputs

    connection, defs, design = _native_inputs("bernoulli")
    try:
        enrolled = connection.table("enrolled").execute()
        index = enrolled["unit_id"].str[:8].astype(int)
        late = index >= 48
        enrolled.loc[late, "ts"] = pd.Timestamp("2025-01-17", tz="UTC")
        connection.create_table("enrolled", enrolled, overwrite=True)
        analysis = make_binding(connection, defs, experiment=defs.experiments[0], design=design)
        context = artifact_context(defs, defs.experiments[0], "error")
        store = WarehouseArtifactStore(connection, schema_name="artifacts")
        reference = publish_unit_day_artifact(*analysis, store=store)
        adopted_experiment, adopted = from_unit_day_artifact(
            store, reference, expected_context=context
        )
        with adopted:
            snapshot = workflows.capture_sequential(
                adopted_experiment, adopted, finalized=True, as_of=date(2025, 1, 16)
            )
        assert snapshot.assignment_counts == {"control": 48, "treatment": 48}
    finally:
        connection.disconnect()


pytestmark = pytest.mark.integration
