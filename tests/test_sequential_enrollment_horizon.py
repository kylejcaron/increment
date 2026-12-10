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


def test_frame_arm_with_no_horizon_enrollment_stays_at_zero():
    """An arm with no unit enrolled by the horizon is reported at zero, not dropped."""
    cohorts = [("control", 96, 0, 0), ("treatment", 96, 1, 2)]
    analysis = _enrollment_analysis(_enrollment_frame(cohorts), window_days=1)
    snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=_iso_day(0))
    assert snapshot.assignment_counts == {"control": 96, "treatment": 0}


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

    from tests.test_sequential_public_sources import _native_inputs

    connection, defs, design = _native_inputs("bernoulli")
    try:
        enrolled = connection.table("enrolled").execute()
        index = enrolled["unit_id"].str[:8].astype(int)
        late = index >= 48
        enrolled.loc[late, "ts"] = pd.Timestamp("2025-01-17", tz="UTC")
        connection.create_table("enrolled", enrolled, overwrite=True)
        snapshot = _adopted_artifact_snapshot(connection, defs, design)
        assert snapshot.assignment_counts == {"control": 48, "treatment": 48}
    finally:
        connection.disconnect()


def test_native_arm_with_no_horizon_enrollment_stays_at_zero():
    """An arm with no unit enrolled by the horizon is reported at zero, not dropped."""
    import pandas as pd

    from tests.analysis_factory import make_binding
    from tests.test_sequential_public_sources import _native_inputs

    connection, defs, design = _native_inputs("bernoulli")
    try:
        enrolled = connection.table("enrolled").execute()
        expected_control = int((enrolled["group_id"] == "control").sum())
        late = enrolled["group_id"] == "treatment"
        enrolled.loc[late, "ts"] = pd.Timestamp("2025-01-17", tz="UTC")
        connection.create_table("enrolled", enrolled, overwrite=True)
        analysis = make_binding(connection, defs, experiment=defs.experiments[0], design=design)
        snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=date(2025, 1, 16))
        assert snapshot.assignment_counts == {"control": expected_control, "treatment": 0}
    finally:
        connection.disconnect()


def test_native_triggered_counts_follow_the_trigger_horizon():
    """A unit counts as triggered once its trigger falls on or before the horizon."""
    import pandas as pd

    from tests.test_sequential_public_sources import _native_fixture

    connection, _defs, analysis = _native_fixture("bernoulli", triggered=True)
    try:
        enrolled = connection.table("enrolled").execute()
        events = connection.table("events").execute()
        is_trigger = events["event"] == "triggered_event"
        index = events["unit_id"].str[:8].astype(int)
        events.loc[is_trigger & (index < 6), "ts"] = pd.Timestamp("2025-01-17", tz="UTC")
        connection.create_table("events", events, overwrite=True)
        horizon_end = pd.Timestamp("2025-01-16 23:59:59", tz="UTC")
        triggered_units = events.loc[is_trigger & (events["ts"] <= horizon_end), "unit_id"]
        groups = enrolled.set_index("unit_id")["group_id"]
        expected = dict.fromkeys(groups.unique(), 0)
        for group in groups[groups.index.isin(triggered_units)]:
            expected[group] += 1
        snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=date(2025, 1, 16))
        assert snapshot.triggered is not None
        assert snapshot.triggered.assignment_counts == expected
    finally:
        connection.disconnect()


def _adopted_artifact_snapshot(
    connection,
    defs,
    design,
    *,
    kinds=("assignment_counts",),
    source_snapshot_evidence=None,
    policy="error",
    as_of=date(2025, 1, 16),
):
    """Publish the native fixture as an artifact, adopt it, and capture it at *as_of*."""
    from increment import from_unit_day_artifact
    from increment.artifacts import publish_unit_day_artifact
    from increment.query.artifact_contract import unit_day_artifact_extension_catalog
    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore
    from tests.analysis_factory import make_binding

    analysis = make_binding(
        connection,
        defs,
        experiment=defs.experiments[0],
        design=design,
        on_mixed_assignment=policy,
        source_snapshot_evidence=source_snapshot_evidence,
    )
    context = artifact_context(defs, defs.experiments[0], policy)
    store = WarehouseArtifactStore(connection, schema_name="artifacts")
    extensions = [
        entry.request
        for entry in unit_day_artifact_extension_catalog(context)
        if entry.request.kind in kinds
    ]
    reference = publish_unit_day_artifact(*analysis, store=store, extensions=extensions)
    adopted_experiment, adopted = from_unit_day_artifact(store, reference, expected_context=context)
    with adopted:
        return workflows.capture_sequential(
            adopted_experiment, adopted, finalized=True, as_of=as_of
        )


def test_artifact_arm_with_no_horizon_enrollment_stays_at_zero():
    """An arm with no unit enrolled by the horizon is reported at zero, not dropped."""
    import pandas as pd

    from tests.test_sequential_public_sources import _native_inputs

    connection, defs, design = _native_inputs("bernoulli")
    try:
        enrolled = connection.table("enrolled").execute()
        is_treatment = enrolled["group_id"] == "treatment"
        enrolled.loc[is_treatment, "ts"] = pd.Timestamp("2025-01-17", tz="UTC")
        connection.create_table("enrolled", enrolled, overwrite=True)
        horizon_end = pd.Timestamp("2025-01-16 23:59:59", tz="UTC")
        expected_control = int(
            ((enrolled["group_id"] == "control") & (enrolled["ts"] <= horizon_end)).sum()
        )
        snapshot = _adopted_artifact_snapshot(connection, defs, design)
        assert snapshot.assignment_counts == {"control": expected_control, "treatment": 0}
    finally:
        connection.disconnect()


def _mixed_policy_native_inputs(policy):
    """The native fixture keyed to *policy*, plus a mixed and an unassigned unit enrolled late."""
    import pandas as pd

    from increment.estimators import SequentialRegistration
    from increment.semantics.models import AnalysisPlan, InferenceSpec
    from increment.sequential_source import native_observation_mapping, sequential_definition_id
    from tests.test_sequential_public_sources import _native_inputs

    connection, defs, design = _native_inputs("bernoulli")
    experiment = defs.experiments[0]
    registration = experiment.plan.inference.registration
    mapping = native_observation_mapping(defs, experiment, on_mixed_assignment=policy)
    keyed = SequentialRegistration.model_validate(
        {
            **registration.model_dump(),
            "definitions_id": sequential_definition_id(
                defs.metrics, design, source_mapping=mapping
            ),
        }
    )
    plan = AnalysisPlan(
        primary=experiment.plan.primary,
        inference=InferenceSpec(kind="always_valid", registration=keyed),
    )
    keyed_experiment = experiment.model_copy(update={"plan": plan})
    defs = defs.model_copy(update={"experiments": (keyed_experiment,)})
    late = pd.Timestamp("2025-01-17", tz="UTC")
    enrolled = connection.table("enrolled").execute()
    extra = pd.DataFrame(
        [
            {"unit_id": "mixed-unit", "group_id": "control", "ts": late},
            {"unit_id": "mixed-unit", "group_id": "treatment", "ts": late},
            {"unit_id": "unassigned-unit", "group_id": None, "ts": late},
        ]
    )
    connection.create_table(
        "enrolled", pd.concat([enrolled, extra], ignore_index=True), overwrite=True
    )
    return connection, defs, design


def test_artifact_mixed_and_unassigned_totals_match_native_capture():
    """Mixed and unassigned totals count the whole source, so an adopted artifact reports
    the same totals as native capture, including units enrolled after the horizon."""
    import warnings

    from increment.errors import IncrementWarning
    from tests.analysis_factory import make_binding

    connection, defs, design = _mixed_policy_native_inputs("warn")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IncrementWarning)
            analysis = make_binding(
                connection,
                defs,
                experiment=defs.experiments[0],
                design=design,
                on_mixed_assignment="warn",
            )
            native = workflows.capture_sequential(
                *analysis, finalized=True, as_of=date(2025, 1, 16)
            )
            adopted = _adopted_artifact_snapshot(connection, defs, design, policy="warn")
        assert native.assignment_counts is not None
        assert native.assignment_counts["(mixed assignment)"] == 1
        assert native.assignment_counts["(unassigned)"] == 1
        assert adopted.assignment_counts == native.assignment_counts
    finally:
        connection.disconnect()


def test_artifact_triggered_counts_follow_the_trigger_horizon():
    """An adopted artifact counts a unit as triggered once its trigger falls on or before
    the horizon, the same as native capture."""
    import pandas as pd

    from tests.test_sequential_public_sources import _certified_fixture_evidence, _native_inputs

    connection, defs, design = _native_inputs("bernoulli", triggered=True)
    try:
        enrolled = connection.table("enrolled").execute()
        events = connection.table("events").execute()
        is_trigger = events["event"] == "triggered_event"
        index = events["unit_id"].str[:8].astype(int)
        events.loc[is_trigger & (index < 6), "ts"] = pd.Timestamp("2025-01-17", tz="UTC")
        connection.create_table("events", events, overwrite=True)
        horizon_end = pd.Timestamp("2025-01-16 23:59:59", tz="UTC")
        triggered_units = events.loc[is_trigger & (events["ts"] <= horizon_end), "unit_id"]
        groups = enrolled.set_index("unit_id")["group_id"]
        expected = dict.fromkeys(groups.unique(), 0)
        for group in groups[groups.index.isin(triggered_units)]:
            expected[group] += 1

        snapshot = _adopted_artifact_snapshot(
            connection,
            defs,
            design,
            kinds={"trigger_population", "trigger_measure_stats", "assignment_counts"},
            source_snapshot_evidence=_certified_fixture_evidence(),
        )
        assert snapshot.triggered is not None
        assert snapshot.triggered.assignment_counts == expected
    finally:
        connection.disconnect()


pytestmark = pytest.mark.integration


def test_capture_before_any_enrollment_reports_missing_counts_not_a_crash():
    cohorts = [("control", 96, 0, 2), ("treatment", 96, 1, 2)]
    analysis = _enrollment_analysis(_enrollment_frame(cohorts), window_days=1)
    workflows.capture_sequential(*analysis, finalized=True, as_of=_iso_day(0))
    assert _integrity_status(analysis) == "not_checked_missing_counts"


def test_frame_registered_arm_with_no_rows_yet_reports_zero():
    cohorts = [("control", 96, 0, 0)]
    analysis = _enrollment_analysis(_enrollment_frame(cohorts), window_days=1)
    snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=_iso_day(0))
    assert snapshot.assignment_counts == {"control": 96, "treatment": 0}


def test_frame_post_horizon_undeclared_arm_does_not_enter_an_earlier_capture():
    cohorts = [("control", 96, 0, 0), ("treatment", 96, 1, 0), ("stray", 32, 1, 2)]
    analysis = _enrollment_analysis(_enrollment_frame(cohorts), window_days=1)
    snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=_iso_day(0))
    assert snapshot.assignment_counts == {"control": 96, "treatment": 96}


def test_native_registered_arm_with_no_rows_yet_reports_zero():
    from tests.analysis_factory import make_binding
    from tests.test_sequential_public_sources import _native_inputs

    connection, defs, design = _native_inputs("bernoulli")
    try:
        enrolled = connection.table("enrolled").execute()
        expected_control = int((enrolled["group_id"] == "control").sum())
        connection.create_table(
            "enrolled", enrolled[enrolled["group_id"] == "control"], overwrite=True
        )
        analysis = make_binding(connection, defs, experiment=defs.experiments[0], design=design)
        snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=date(2025, 1, 16))
        assert snapshot.assignment_counts == {"control": expected_control, "treatment": 0}
    finally:
        connection.disconnect()


def test_native_post_horizon_undeclared_arm_does_not_enter_an_earlier_capture():
    import pandas as pd

    from tests.analysis_factory import make_binding
    from tests.test_sequential_public_sources import _native_inputs

    connection, defs, design = _native_inputs("bernoulli")
    try:
        enrolled = connection.table("enrolled").execute()
        expected = {
            arm: int((enrolled["group_id"] == arm).sum()) for arm in ("control", "treatment")
        }
        stray = enrolled.head(8).copy()
        stray["unit_id"] = stray["unit_id"] + "-stray"
        stray["group_id"] = "stray"
        stray["ts"] = pd.Timestamp("2025-01-17", tz="UTC")
        connection.create_table(
            "enrolled", pd.concat([enrolled, stray], ignore_index=True), overwrite=True
        )
        analysis = make_binding(connection, defs, experiment=defs.experiments[0], design=design)
        snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=date(2025, 1, 16))
        assert snapshot.assignment_counts == expected
    finally:
        connection.disconnect()


def test_artifact_post_horizon_undeclared_arm_does_not_enter_an_earlier_capture():
    import pandas as pd

    from tests.test_sequential_public_sources import _native_inputs

    connection, defs, design = _native_inputs("bernoulli")
    try:
        enrolled = connection.table("enrolled").execute()
        expected = {
            arm: int((enrolled["group_id"] == arm).sum()) for arm in ("control", "treatment")
        }
        stray = enrolled.head(8).copy()
        stray["unit_id"] = stray["unit_id"] + "-stray"
        stray["group_id"] = "stray"
        stray["ts"] = pd.Timestamp("2025-01-17", tz="UTC")
        connection.create_table(
            "enrolled", pd.concat([enrolled, stray], ignore_index=True), overwrite=True
        )
        snapshot = _adopted_artifact_snapshot(connection, defs, design)
        assert snapshot.assignment_counts == expected
    finally:
        connection.disconnect()


def test_artifact_registered_arm_with_no_rows_yet_reports_zero():
    from tests.test_sequential_public_sources import _native_inputs

    connection, defs, design = _native_inputs("bernoulli")
    try:
        enrolled = connection.table("enrolled").execute()
        expected_control = int((enrolled["group_id"] == "control").sum())
        connection.create_table(
            "enrolled", enrolled[enrolled["group_id"] == "control"], overwrite=True
        )
        snapshot = _adopted_artifact_snapshot(connection, defs, design)
        assert snapshot.assignment_counts == {"control": expected_control, "treatment": 0}
    finally:
        connection.disconnect()


def test_frame_arm_enrolled_after_the_horizon_leaves_an_earlier_capture_unchanged():
    controls = [("control", 32, 0, 0)]
    before = _enrollment_analysis(_enrollment_frame(controls), window_days=1)
    earlier = workflows.capture_sequential(*before, finalized=True, as_of=_iso_day(0))

    later = [*controls, ("treatment", 160, 1, 2)]
    after = _enrollment_analysis(_enrollment_frame(later), window_days=1)
    recaptured = workflows.capture_sequential(*after, finalized=True, as_of=_iso_day(0))

    assert recaptured.assignment_counts == {"control": 32, "treatment": 0}
    assert recaptured.assignment_counts == earlier.assignment_counts
    assert recaptured.prefix_id == earlier.prefix_id


@pytest.mark.parametrize(
    ("window_days", "as_of"),
    [
        (2, date(2025, 1, 16)),
        # A one-day window finalizes each unit on its enrollment day, so the late enrollee
        # enters an enrollment-only cohort by this as-of date while lacking an outcome.
        (1, date(2025, 1, 16)),
    ],
)
def test_artifact_capture_drops_post_cutoff_enrollee_like_native_capture(window_days, as_of):
    """A unit enrolled after the snapshot cutoff has no observed outcome; adopted capture drops it.

    The late enrollees fall inside the horizon by enrollment day, so an enrollment-only cohort
    keeps them and fails on missing outcomes; native capture excludes them.
    """
    from datetime import UTC, datetime

    from increment.artifacts import SourceSnapshotEvidence
    from tests.analysis_factory import make_binding
    from tests.test_sequential_public_sources import _native_inputs

    connection, defs, design = _native_inputs("bernoulli", window_days=window_days)
    try:
        enrolled = connection.table("enrolled").execute()
        index = enrolled["unit_id"].str[:8].astype(int)
        late = (index >= 24) & (index < 48)
        enrolled.loc[late, "ts"] = pd.Timestamp("2025-01-02 10:00", tz="UTC")
        connection.create_table("enrolled", enrolled, overwrite=True)
        evidence = SourceSnapshotEvidence(datetime(2025, 1, 2, 9, tzinfo=UTC))
        native = workflows.capture_sequential(
            *make_binding(
                connection,
                defs,
                experiment=defs.experiments[0],
                design=design,
                source_snapshot_evidence=evidence,
            ),
            finalized=True,
            as_of=as_of,
        )
        adopted = _adopted_artifact_snapshot(
            connection, defs, design, source_snapshot_evidence=evidence, as_of=as_of
        )
        assert adopted.assignment_counts == native.assignment_counts
        assert adopted.records == native.records
    finally:
        connection.disconnect()
