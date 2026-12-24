import copy
import pickle
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from increment.errors import CodedError
from increment.store import Run, SavedRun
from increment.store.types import latest_run


def test_run_rejects_missing_roster():
    with pytest.raises(CodedError) as error:
        Run(
            experiment_id="exp",
            run_id="r1",
            analysis_spec_hash="spec",
            execution_identity_hash="exec",
            registration_hash=None,
            expected_roster=(),
            cells=(),
            metadata=None,
            captured_at=datetime.now(UTC),
            committed_at=datetime.now(UTC),
        )
    assert error.value.code == "store.run.roster_mismatch"


def _empty(
    run_id,
    *,
    analysis_spec_hash="spec",
    committed_at=datetime(2026, 1, 2, 12, tzinfo=UTC),
) -> Run:
    return Run(
        experiment_id="exp",
        run_id=run_id,
        analysis_spec_hash=analysis_spec_hash,
        execution_identity_hash="exec",
        registration_hash=None,
        expected_roster=(),
        cells=(),
        metadata=None,
        captured_at=datetime(2026, 1, 1, tzinfo=UTC),
        committed_at=committed_at,
        empty_selection_reason="empty_metric_selection",
    )


def test_latest_run_orders_by_instant_then_run_id_then_analysis_hash():
    utc_noon = _empty("run-2")
    same_instant = _empty(
        "run-1", committed_at=datetime(2026, 1, 2, 14, tzinfo=timezone(timedelta(hours=2)))
    )
    for pair in ((utc_noon, same_instant), (same_instant, utc_noon)):
        assert latest_run(pair).run_id == "run-2"  # wall-clock text would pick run-1
    low, high = _empty("run-1", analysis_spec_hash="aaa"), _empty("run-1", analysis_spec_hash="bbb")
    for pair in ((low, high), (high, low)):
        assert latest_run(pair).analysis_spec_hash == "bbb"
    later = _empty("run-0", committed_at=datetime(2026, 1, 3, tzinfo=UTC))
    assert latest_run((later, utc_noon, high)) is later


def _saved(**changes) -> SavedRun:
    return replace(_SAVED, **changes)


_SAVED = SavedRun(
    experiment_id="exp",
    analysis_spec_hash="spec",
    run_id="r1",
    committed_at=datetime(2026, 1, 2, tzinfo=UTC),
    manifest_hash="sha256:" + "0" * 64,
    metrics=("value",),
    methods=(),
    paired=False,
)


def _refusal(build) -> tuple[str, object, CodedError]:
    with pytest.raises(CodedError) as error:
        build()
    return error.value.code, error.value.context["field"], error.value


def test_hand_built_saved_run_refuses_with_a_runs_codes():
    def build(**changes):
        return lambda: _saved(**changes)

    code, field, _ = _refusal(build(run_id=""))
    assert (code, field) == ("store.run.identity_incomplete", "run_id")
    assert (code, field) == _refusal(lambda: _empty(""))[:2]
    assert _refusal(build(experiment_id="", run_id=""))[:2] == (
        "store.run.identity_incomplete",
        "experiment_id",
    )
    assert _refusal(build(analysis_spec_hash=""))[:2] == (
        "store.run.identity_incomplete",
        "analysis_spec_hash",
    )
    assert _refusal(build(committed_at=datetime(2026, 1, 2)))[:2] == (
        "store.run.timestamp_invalid",
        "committed_at",
    )
    code, field, error = _refusal(build(manifest_hash="sha256:abc"))
    assert (code, field) == ("store.run.corrupt", "manifest_hash")
    assert error.context["run_id"] == "r1"
    assert _refusal(build(manifest_hash="sha256:abc", run_id=""))[:2] == (
        "store.run.corrupt",
        "manifest_hash",
    )
    for clone in (pickle.loads(pickle.dumps(error)), copy.deepcopy(error)):
        assert (clone.code, dict(clone.context)) == (error.code, dict(error.context))
