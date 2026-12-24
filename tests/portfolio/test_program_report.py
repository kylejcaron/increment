"""Program reports retain the original ledger and saved sampling evidence."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from math import sqrt
from typing import TYPE_CHECKING, Literal
from zoneinfo import ZoneInfo

import pyarrow as pa
import pytest

from increment import AnalysisPlan, Randomized, from_frame, run
from increment.errors import CodedError
from increment.frame import MetricSpec
from increment.portfolio import (
    DeploymentEvent,
    EvidenceCorpus,
    ExperimentStop,
    PortfolioExperiment,
    ProgramReport,
    ReplicationComparison,
    TerminalDecision,
    TrialAvailability,
    TrialEvidence,
    TrialRegistration,
    summarize_program,
)
from increment.store import ParquetResultsStore, Run

if TYPE_CHECKING:
    from pathlib import Path

_DAY = timedelta(days=1)
_REGISTERED = datetime(2025, 1, 1, tzinfo=UTC)
_T_975_DF_2 = 4.302652729749464


def _saved(
    store: ParquetResultsStore,
    eid: str,
    effect: float,
    se: float,
    *,
    captured_at: datetime = _REGISTERED + 7 * _DAY,
    counts: tuple[int, int] = (2, 2),
    skip: bool = False,
    missing_treatment: int = 0,
    second_metric: bool = False,
) -> Run:
    nc, nt = counts
    spread = se / sqrt(2)
    orders: list[float | None] = [10 + (-1) ** i * spread for i in range(nc)] + [
        None if i < missing_treatment else 10 + effect + (-1) ** i * spread for i in range(nt)
    ]
    data = {"unit": list(range(nc + nt)), "arm": ["control"] * nc + ["treatment"] * nt}
    frame = pa.table({**data, "orders": orders, **({"visits": orders} if second_metric else {})})
    metrics = [MetricSpec(name="orders", type="mean", missing="skip" if skip else "error")]
    if second_metric:
        metrics.append(MetricSpec(name="visits", type="mean"))
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=metrics,
        plan=AnalysisPlan(primary="orders"),
        experiment_id=eid,
    )

    with reader:
        terminal = run(experiment, reader, run_id="terminal").run
    assert isinstance(terminal, Run)
    saved = replace(
        terminal,
        captured_at=captured_at,
        committed_at=captured_at,
        cells=tuple(
            replace(cell, provenance=replace(cell.provenance, created_at=captured_at))
            for cell in terminal.cells
        ),
    )
    store.put(saved)
    return store.open_run(eid, saved.analysis_spec_hash, "terminal").run


def _trial(eid: str, saved: Run | None = None, *, group: str | None = None) -> TrialEvidence:
    registration = TrialRegistration(
        experiment_id=eid,
        expected_manifest=saved.manifest_hash if saved is not None else None,
        definition_version="v1",
        intervention_class="checkout",
        population="customers",
        observation_window="seven days",
        independence_group=group or eid,
        control="control",
        treatment="treatment",
    )
    if saved is None:
        return TrialEvidence(registration=registration, unavailable_reason="assignment cancelled")
    return TrialEvidence.capture(registration, saved)


def _experiment(
    eid: str,
    *,
    outcome: Literal["win", "loss"] | None = None,
    stopped: bool = False,
    registered: datetime | None = None,
) -> PortfolioExperiment:
    if registered is None:
        registered = _REGISTERED + (_DAY if outcome == "loss" else timedelta())
    observed = registered + _DAY * 2
    return PortfolioExperiment(
        experiment_id=eid,
        intervention_class="checkout",
        registered_at=registered,
        registration_available_at=registered,
        rule_id="checkout-rule",
        rule_version="1",
        decisions=()
        if outcome is None
        else (
            TerminalDecision(
                outcome=outcome,
                occurred_at=observed,
                available_at=observed,
                rule_id="checkout-rule",
                rule_version="1",
            ),
        ),
        stops=()
        if not stopped
        else (ExperimentStop(occurred_at=observed, available_at=observed, reason="cancelled"),),
        deployments=()
        if outcome != "win"
        else (DeploymentEvent(occurred_at=observed, available_at=observed, launched=True),),
    )


def _archive(saved: Run) -> TrialAvailability:
    return TrialAvailability(
        experiment_id=saved.experiment_id,
        run=saved,
        manifest_hash=saved.manifest_hash,
        pinned_at=saved.committed_at,
        available_at=saved.committed_at + _DAY,
    )


@pytest.mark.integration
def test_saved_welch_sidecar_keeps_point_sign_but_not_established_direction(tmp_path: Path) -> None:
    store = ParquetResultsStore(tmp_path)
    saved = _saved(store, "checkout", 3, 1.4)
    trial = _trial("checkout", saved)
    opened = store.open_run("checkout", saved.analysis_spec_hash, "terminal").run

    report = summarize_program(
        [_experiment("checkout", outcome="win")],
        EvidenceCorpus(trials=(trial,), selection="outcome_independent"),
        cutoff=opened.committed_at + 2 * _DAY,
        archives=[_archive(opened)],
        metric="orders",
    )
    (row,) = report.rows
    assert row.status == "observed"
    assert (row.estimate, row.standard_error) == pytest.approx((3, 1.4))
    assert 3 - 1.96 * 1.4 > 0
    assert (row.lower, row.upper) == pytest.approx((3 - _T_975_DF_2 * 1.4, 3 + _T_975_DF_2 * 1.4))
    assert row.interval_width == pytest.approx(2 * _T_975_DF_2 * 1.4)
    assert row.confidence_level == pytest.approx(0.95)
    assert (row.reference, row.degrees_of_freedom) == ("t", pytest.approx(2))
    assert row.family is not None and row.family.complete
    assert (report.n_qualified_inference, report.n_with_covariance) == (1, 0)
    assert row.point_sign == "positive"
    assert row.direction == "inconclusive"


@pytest.mark.integration
@pytest.mark.parametrize(("width", "shared"), [(0.2, False), (3.0, True)])
def test_identical_decisions_do_not_imply_equal_precision_or_independent_reversal(
    tmp_path: Path, width: float, shared: bool
) -> None:
    store = ParquetResultsStore(tmp_path)
    ids = ("win", "loss", "stopped", "missing")
    original_run = _saved(store, ids[0], 2, width / _T_975_DF_2)
    (original_effect,) = _trial(ids[0], original_run).effects
    comparison = ReplicationComparison(
        original_experiment_id=ids[0],
        original_cell_hash=original_effect.identity.hash(),
        replication_experiment_id=ids[1],
        replication_metric="orders",
        replication_control="control",
        replication_treatment="treatment",
        expected_sign="positive",
        available_at=_archive(original_run).available_at,
    )
    roster = (
        _experiment(ids[0], outcome="win"),
        _experiment(ids[1], outcome="loss", registered=comparison.available_at + _DAY),
        _experiment(ids[2], stopped=True),
        _experiment(ids[3]),
    )
    saved = [
        original_run,
        _saved(store, ids[1], -1, width / _T_975_DF_2, captured_at=roster[1].registered_at + _DAY),
    ]
    trials = tuple(_trial(r.experiment_id, r, group="reused" if shared else None) for r in saved)
    corpus = EvidenceCorpus(trials=(*trials, _trial(ids[2])), selection="outcome_independent")
    archives = (
        *(_archive(r) for r in saved),
        TrialAvailability(
            experiment_id=ids[2],
            available_at=roster[2].registered_at + 2 * _DAY,
            unavailable_reason="assignment cancelled",
        ),
    )
    cutoff = max(archives[1].available_at, roster[1].registered_at + 2 * _DAY) + _DAY

    def summarize(
        *replications: ReplicationComparison, source: EvidenceCorpus = corpus
    ) -> ProgramReport:
        return summarize_program(
            roster,
            source,
            cutoff=cutoff,
            archives=archives,
            metric="orders",
            replications=replications,
        )

    report = summarize()
    decisions = report.decisions
    assert (
        decisions.n_eligible,
        decisions.n_win,
        decisions.n_loss,
        decisions.n_stopped,
        decisions.n_missing,
    ) == (4, 1, 1, 1, 1)
    assert decisions.n_launched == 1
    assert (report.n_observed, report.n_missing_evidence, report.n_invalid_evidence) == (2, 2, 0)
    rows = {r.experiment_id: r for r in report.rows}
    original, replication = rows[ids[0]], rows[ids[1]]
    assert [original.interval_width, replication.interval_width] == pytest.approx([2 * width] * 2)
    assert (original.direction, replication.direction) == (
        ("inconclusive", "inconclusive") if shared else ("positive", "negative")
    )
    assert report.has_independent_opposite_directions is not shared
    assert report.shared_independence_groups == (("reused",) if shared else ())
    assert rows[ids[2]].reason == "assignment cancelled"
    assert rows[ids[3]].estimate is None and rows[ids[3]].status == "missing"
    assert report.replication_status == "no_prior_declaration"
    assert original.identity is not None and replication.identity is not None
    assert comparison.original_cell_hash == original.identity.hash()
    (declared,) = summarize(comparison).replications
    assert declared.status == ("shared_group" if shared else "reversed")
    assert (declared.original.interval_width, declared.replication.interval_width) == pytest.approx(
        (2 * width, 2 * width)
    )
    if shared:
        independent = _trial(saved[1].experiment_id, saved[1])
        source = EvidenceCorpus(
            trials=(trials[0], independent, _trial(ids[2])), selection="outcome_independent"
        )
        (sign_change,) = summarize(comparison, source=source).replications
        assert sign_change.status == "sign_change_only"
    else:
        late = replace(comparison, available_at=roster[1].registered_at)
        assert summarize(late).replication_status == "no_prior_declaration"
        for premature_at in (original_run.captured_at - _DAY, archives[0].pinned_at):
            assert premature_at is not None
            premature = replace(comparison, available_at=premature_at)
            (rejected,) = summarize(premature).replications
            assert rejected.status == "original_not_available_at_declaration"
        (wrong_sign,) = summarize(replace(comparison, expected_sign="negative")).replications
        assert wrong_sign.status == "original_not_in_expected_direction"
        wrong_pin = replace(comparison, original_cell_hash=replication.identity.hash())
        (wrong_cell,) = summarize(wrong_pin).replications
        assert wrong_cell.status == "source_mismatch"
        wrong_arm = replace(comparison, replication_treatment="another treatment")
        (wrong_comparison,) = summarize(wrong_arm).replications
        assert wrong_comparison.status == "source_mismatch"
        changed_window = trials[1].registration.model_copy(
            update={"observation_window": "two days"}
        )
        source = EvidenceCorpus(
            trials=(trials[0], trials[1].model_copy(update={"registration": changed_window})),
            selection="outcome_independent",
        )
        not_comparable = summarize(comparison, source=source)
        assert not not_comparable.has_independent_opposite_directions
        assert not_comparable.replications[0].status == "not_comparable"


@pytest.mark.integration
def test_replication_captured_before_registration_is_not_prospective(tmp_path: Path) -> None:
    store = ParquetResultsStore(tmp_path)
    original = _saved(store, "original", 2, 0.1)
    archive = _archive(original)
    replicate = _saved(store, "replicate", -2, 0.1, captured_at=archive.available_at + _DAY)
    trials = (_trial("original", original), _trial("replicate", replicate))
    report = summarize_program(
        [
            _experiment("original"),
            _experiment("replicate", registered=replicate.captured_at + _DAY),
        ],
        EvidenceCorpus(trials=trials, selection="outcome_independent"),
        cutoff=replicate.committed_at + 3 * _DAY,
        archives=[archive, _archive(replicate)],
        metric="orders",
        replications=[
            ReplicationComparison(
                original_experiment_id="original",
                original_cell_hash=trials[0].effects[0].identity.hash(),
                replication_experiment_id="replicate",
                replication_metric="orders",
                replication_control="control",
                replication_treatment="treatment",
                expected_sign="positive",
                available_at=archive.available_at,
            )
        ],
    )
    (comparison,) = report.replications
    assert comparison.original.direction == "positive"
    assert comparison.replication.direction == "negative"
    assert comparison.status == "replication_captured_before_registration"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("counts", "missing", "direction", "reason"),
    [
        ((8, 8), 0, "negative", None),
        ((8, 8), 4, "unavailable", "incomplete_assigned_outcomes"),
        ((96, 8), 0, "unavailable", "assignment_integrity_failed"),
    ],
)
def test_program_direction_requires_comparable_assigned_outcomes(
    tmp_path: Path, counts: tuple[int, int], missing: int, direction: str, reason: str | None
) -> None:
    store = ParquetResultsStore(tmp_path)
    original = _saved(store, "original", 2, 0.1, counts=(4, 4), skip=True)
    replicate = _saved(
        store, "replicate", -2, 0.1, counts=counts, skip=True, missing_treatment=missing
    )
    trials = (_trial("original", original), _trial("replicate", replicate))
    report = summarize_program(
        [_experiment("original"), _experiment("replicate")],
        EvidenceCorpus(trials=trials, selection="outcome_independent"),
        cutoff=replicate.committed_at + 2 * _DAY,
        archives=[_archive(original), _archive(replicate)],
        metric="orders",
    )
    measured = next(row for row in report.rows if row.experiment_id == "replicate")
    assert measured.estimate == pytest.approx(-2)
    assert measured.upper is not None and measured.upper < 0
    assert measured.direction == direction and measured.reason_code == reason
    assert report.has_independent_opposite_directions is (reason is None)


@pytest.mark.integration
def test_corpus_covariance_is_not_present_in_an_unpinned_native_run(tmp_path: Path) -> None:
    saved = _saved(
        ParquetResultsStore(tmp_path), "checkout", 2, 0.1, counts=(4, 4), second_metric=True
    )
    ordinary = _trial("checkout", saved)
    error = next(effect.standard_error for effect in ordinary.effects if effect.standard_error)
    trial = TrialEvidence.model_validate(
        {
            **ordinary.model_dump(),
            "paired_metrics": ("orders", "visits"),
            "paired_arms": ("treatment",),
            "paired_counts": (("control", 4), ("treatment", 4)),
            "covariance": ((error**2, 0), (0, error**2)),
        }
    )
    archive = _archive(saved)
    report = summarize_program(
        [_experiment("checkout")],
        EvidenceCorpus(trials=(trial,), selection="outcome_independent"),
        cutoff=archive.available_at + _DAY,
        archives=[archive],
        metric="orders",
    )
    assert report.rows[0].direction == "positive"
    assert report.n_with_covariance == 0


def test_undated_corpus_unavailability_is_not_visible_before_dated_archive():
    roster = [_experiment("cancelled")]
    outcome = TrialAvailability(
        experiment_id="cancelled",
        available_at=_REGISTERED + 3 * _DAY,
        unavailable_reason="assignment cancelled",
    )
    corpus = EvidenceCorpus(trials=(_trial("cancelled"),), selection="outcome_independent")
    before = summarize_program(
        roster, corpus, cutoff=outcome.available_at, archives=[outcome], metric="orders"
    )
    assert before.rows[0].reason_code == "archive_not_available"
    after = summarize_program(
        roster, corpus, cutoff=outcome.available_at + _DAY, archives=[outcome], metric="orders"
    )
    assert after.rows[0].reason == "assignment cancelled"


@pytest.mark.integration
def test_archive_pin_and_first_availability_are_both_needed_at_cutoff(tmp_path: Path) -> None:
    opened = _saved(ParquetResultsStore(tmp_path), "later", 2, 0.1)
    roster = [_experiment("later", outcome="win")]
    corpus = EvidenceCorpus(trials=(_trial("later", opened),), selection="outcome_independent")
    archive = _archive(opened)
    cutoff = archive.available_at + _DAY
    missing = TrialAvailability(
        experiment_id="later",
        available_at=archive.available_at,
        unavailable_reason="awaiting export",
    )

    def summarize(*archives: TrialAvailability, as_of: datetime = cutoff) -> ProgramReport:
        return summarize_program(roster, corpus, cutoff=as_of, archives=archives, metric="orders")

    before = summarize(missing)
    assert before.rows[0].reason == "awaiting export"
    for late in (
        replace(archive, pinned_at=cutoff),
        replace(archive, available_at=cutoff + _DAY),
    ):
        assert summarize(missing, late) == before
        assert summarize(late, as_of=cutoff + 2 * _DAY).rows[0].direction == "positive"


def test_archive_in_second_repeated_hour_is_hidden_from_first_hour_cutoff() -> None:
    local = ZoneInfo("America/New_York")
    earlier_cutoff = datetime(2025, 11, 2, 1, 30, tzinfo=local)
    available = datetime(2025, 11, 2, 1, 15, tzinfo=local, fold=1)
    later_cutoff = datetime(2025, 11, 2, 1, 30, tzinfo=local, fold=1)
    archive = TrialAvailability(
        experiment_id="later", available_at=available, unavailable_reason="awaiting export"
    )
    roster = [_experiment("later")]
    corpus = EvidenceCorpus(trials=(), selection="outcome_independent")
    earlier = summarize_program(
        roster, corpus, archives=[archive], metric="orders", cutoff=earlier_cutoff
    )
    later = summarize_program(
        roster, corpus, archives=[archive], metric="orders", cutoff=later_cutoff
    )
    assert earlier.rows[0].reason_code == "trial_not_in_corpus"
    assert later.rows[0].reason_code == "archive_unavailable"


@pytest.mark.integration
def test_archive_times_out_of_order_name_their_bound(tmp_path: Path) -> None:
    opened = _saved(ParquetResultsStore(tmp_path), "early", 2, 0.1)
    archive = _archive(opened)
    corpus = EvidenceCorpus(trials=(_trial("early", opened),), selection="outcome_independent")
    minus_five = timezone(timedelta(hours=-5))
    before_saved = (opened.committed_at - timedelta(seconds=1)).astimezone(minus_five)
    naive = archive.available_at.replace(tzinfo=None)
    for available, occurred_at in (
        (before_saved, before_saved.astimezone(UTC).isoformat()),
        (naive, naive.isoformat()),
    ):
        with pytest.raises(CodedError) as error:
            summarize_program(
                [_experiment("early", outcome="win")],
                corpus,
                cutoff=archive.available_at + _DAY,
                archives=[replace(archive, available_at=available)],
                metric="orders",
            )
        assert error.value.code == "portfolio.event.invalid_chronology"
        assert set(error.value.context) == {"event", "occurred_at", "experiment_id", "limit"}
        assert error.value.context["event"] == "archive availability"
        assert error.value.context["occurred_at"] == occurred_at
        assert error.value.context["experiment_id"] == "early"


@pytest.mark.integration
def test_duplicate_visible_archives_and_substituted_manifests_refuse(tmp_path: Path) -> None:
    opened = _saved(ParquetResultsStore(tmp_path), "duplicate", 2, 0.1)
    archive = _archive(opened)
    roster = [_experiment("duplicate", outcome="win")]
    trial = _trial("duplicate", opened)

    def summarize(*archives: TrialAvailability, evidence: TrialEvidence = trial) -> ProgramReport:
        return summarize_program(
            roster,
            EvidenceCorpus(trials=(evidence,), selection="outcome_independent"),
            cutoff=archive.available_at + _DAY,
            archives=archives,
            metric="orders",
        )

    with pytest.raises(CodedError) as duplicate:
        summarize(archive, archive)
    assert duplicate.value.code == "portfolio.program.duplicate_archive"
    assert set(duplicate.value.context) == {"experiment_id", "reason"}
    with pytest.raises(CodedError) as stale:
        summarize(replace(archive, manifest_hash="sha256:" + "0" * 64))
    assert stale.value.code == "portfolio.corpus.run_mismatch"
    assert stale.value.context["experiment_id"] == "duplicate"

    (original,) = trial.effects
    other_identity = original.identity.model_copy(update={"method_config_hash": "other"})
    other = original.model_copy(update={"identity": other_identity})
    ambiguous = TrialEvidence.model_validate(
        {
            **trial.model_dump(),
            "effects": (original, other),
            "cell_scope_hashes": (
                *trial.cell_scope_hashes,
                (other.identity.hash(), trial.analysis_spec_hash),
            ),
        }
    )
    with pytest.raises(CodedError) as cell:
        summarize(archive, evidence=ambiguous)
    assert cell.value.code == "portfolio.program.ambiguous_cell"
