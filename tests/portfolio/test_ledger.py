from datetime import UTC, datetime, timedelta, timezone
from typing import Literal, TypedDict, Unpack

import pytest

from increment.errors import InvalidRequestError
from increment.portfolio import (
    DecisionEvidence,
    DeploymentEvent,
    ExperimentStop,
    IntegrityFinding,
    PortfolioExperiment,
    TerminalDecision,
    summarize_decisions,
)


def _at(day: int) -> datetime:
    return datetime(2026, 1, day, tzinfo=UTC)


class _Records(TypedDict, total=False):
    decisions: tuple[TerminalDecision, ...]
    stops: tuple[ExperimentStop, ...]
    deployments: tuple[DeploymentEvent, ...]
    integrity_findings: tuple[IntegrityFinding, ...]
    decision_derived_from: str


def _experiment(
    name: str, *, registered_on: int = 1, posted_on: int = 1, **records: Unpack[_Records]
) -> PortfolioExperiment:
    return PortfolioExperiment(
        experiment_id=name,
        intervention_class="checkout",
        registered_at=_at(registered_on),
        registration_available_at=_at(posted_on),
        rule_id="decision-rule",
        rule_version="1",
        **records,
    )


def _decision(
    outcome: Literal["win", "loss", "inconclusive"] = "win",
    *,
    posted_on: int = 3,
    version: str = "1",
    evidence: tuple[DecisionEvidence, ...] = (),
) -> TerminalDecision:
    return TerminalDecision(
        occurred_at=_at(3),
        available_at=_at(posted_on),
        rule_id="decision-rule",
        rule_version=version,
        outcome=outcome,
        evidence=evidence,
    )


def _reference(name: str, digit: str = "a", *, posted_on: int = 2) -> DecisionEvidence:
    return DecisionEvidence(
        experiment_id=name,
        digest=f"sha256:{digit * 64}",
        occurred_at=_at(2),
        available_at=_at(posted_on),
        family_id=f"family-{digit}",
        run_id="archived-run",
    )


def test_observed_rates_use_the_registered_denominator():
    launch = DeploymentEvent(occurred_at=_at(4), available_at=_at(4), launched=True)
    stop = ExperimentStop(occurred_at=_at(2), available_at=_at(2), reason="halted")
    report = summarize_decisions(
        (
            _experiment("win", decisions=(_decision(),)),
            _experiment("stopped", stops=(stop,)),
            _experiment("missing"),
            _experiment(
                "loss",
                decisions=(
                    _decision("loss", evidence=(_reference("loss"), _reference("loss", "b"))),
                ),
                deployments=(launch,),
            ),
            _experiment("inconclusive", decisions=(_decision("inconclusive"),)),
        ),
        as_of=_at(4),
    )
    assert {row.experiment_id: row.status for row in report.rows} == {
        "win": "win",
        "stopped": "stopped",
        "missing": "missing",
        "loss": "loss",
        "inconclusive": "inconclusive",
    }
    assert tuple(row.experiment_id for row in report.rows) == (
        "inconclusive",
        "loss",
        "missing",
        "stopped",
        "win",
    )
    assert (report.n_eligible, report.n_completed) == (5, 3)
    assert report.observed_win_fraction == pytest.approx(0.2)
    assert report.completed_win_fraction == pytest.approx(1 / 3)
    assert (report.n_launched, report.n_not_launched, report.n_launch_unknown) == (1, 0, 4)
    assert [row.experiment_id for row in report.rows if row.deployment_status == "launched"] == [
        "loss"
    ]


def test_unposted_registration_and_events_do_not_leak_into_report():
    launch = DeploymentEvent(occurred_at=_at(3), available_at=_at(5), launched=True)
    exp = _experiment("visible", decisions=(_decision(posted_on=5),), deployments=(launch,))
    unposted = _experiment("unposted", registered_on=2, posted_on=5)
    report = summarize_decisions((unposted, exp), as_of=_at(4))
    (row,) = report.model_dump(mode="json")["rows"]
    assert row["experiment_id"] == "visible"
    assert row["status"] == "missing"
    assert row["decision"] is None
    assert row["deployment"] is None
    assert row["deployment_status"] == "unknown"
    assert summarize_decisions((unposted, exp), as_of=_at(5)).n_win == 1


def test_late_integrity_finding_annotates_without_rewriting_a_declared_win():
    finding = IntegrityFinding(occurred_at=_at(3), available_at=_at(6), reason="assignment_issue")
    entry = _experiment("trial", decisions=(_decision(),), integrity_findings=(finding,))
    early = summarize_decisions((entry,), as_of=_at(5))
    late = summarize_decisions((entry,), as_of=_at(6))
    assert early.rows[0].integrity_finding is None
    assert late.rows[0].integrity_finding == finding
    assert early.n_win == late.n_win == 1


def test_stale_confirmation_does_not_establish_no_launch_through_the_cutoff():
    confirmation = DeploymentEvent(occurred_at=_at(3), available_at=_at(3), launched=False)
    entry = _experiment("trial", deployments=(confirmation,))
    current = summarize_decisions((entry,), as_of=_at(3))
    stale = summarize_decisions((entry,), as_of=_at(4))
    assert stale.rows[0].deployment == confirmation
    assert (current.n_not_launched, stale.n_launch_unknown) == (1, 1)
    assert stale.n_not_launched == 0


def test_a_no_launch_confirmation_of_any_age_is_the_latest_fact_without_a_rule():
    from increment.portfolio.ledger import _Timeline, deployment_status

    confirmation = DeploymentEvent(occurred_at=_at(3), available_at=_at(3), launched=False)
    timeline = _Timeline(
        experiment_id="trial",
        registered_at=_at(1),
        registration_available_at=_at(1),
        deployments=(confirmation,),
    )
    assert deployment_status(timeline, _at(9)) == ("unknown", confirmation)
    assert deployment_status(timeline, _at(3)) == ("not_launched", confirmation)
    assert deployment_status(timeline, _at(2)) == ("unknown", None)


def test_confirmed_absence_at_or_after_launch_is_contradictory():
    launch = DeploymentEvent(occurred_at=_at(2), available_at=_at(2), launched=True)
    confirmation = DeploymentEvent(occurred_at=_at(3), available_at=_at(3), launched=False)
    entry = _experiment("trial", deployments=(confirmation, launch))
    with pytest.raises(InvalidRequestError) as error:
        summarize_decisions((entry,), as_of=_at(3))
    assert error.value.code == "portfolio.deployment.conflicting_history"


def test_duplicate_visible_experiment_cannot_expand_the_denominator():
    entry = _experiment("trial")
    with pytest.raises(InvalidRequestError) as error:
        summarize_decisions((entry, entry), as_of=_at(3))
    assert error.value.code == "portfolio.roster.duplicate_experiment"
    assert error.value.context["experiment_id"] == "trial"


@pytest.mark.parametrize(
    ("decisions", "code"),
    [
        ((_decision(), _decision("loss")), "portfolio.decision.conflicting_terminal"),
        ((_decision(version="2"),), "portfolio.decision.rule_mismatch"),
        (
            (_decision(evidence=(_reference("trial", posted_on=4),)),),
            "portfolio.decision.evidence_unavailable_at_decision",
        ),
        (
            (_decision(evidence=(_reference("different-trial"),)),),
            "portfolio.decision.evidence_experiment_mismatch",
        ),
    ],
)
def test_terminal_claims_refuse_conflicting_rules_or_unusable_evidence(decisions, code):
    with pytest.raises(InvalidRequestError) as error:
        summarize_decisions((_experiment("trial", decisions=decisions),), as_of=_at(5))
    assert error.value.code == code


@pytest.mark.parametrize(
    ("entry", "as_of", "event"),
    [
        (
            _experiment(
                "t",
                registered_on=2,
                posted_on=2,
                stops=(
                    ExperimentStop(
                        occurred_at=datetime(2026, 1, 1, tzinfo=UTC),
                        available_at=_at(2),
                        reason="halted",
                    ),
                ),
            ),
            _at(5),
            "stop",
        ),
        (
            _experiment(
                "t",
                integrity_findings=(
                    IntegrityFinding(occurred_at=_at(3), available_at=_at(2), reason="ratio"),
                ),
            ),
            _at(5),
            "integrity finding",
        ),
        (_experiment("t", posted_on=4, decisions=(_decision(),)), _at(5), "decision"),
        (_experiment("t", registered_on=3, posted_on=2), _at(5), "registration"),
        (_experiment("t"), datetime(2026, 1, 5), "cutoff"),
    ],
)
def test_ordering_refusals_name_the_bound_they_broke(entry, as_of, event):
    with pytest.raises(InvalidRequestError) as error:
        summarize_decisions((entry,), as_of=as_of)
    assert error.value.code == "portfolio.event.invalid_chronology"
    assert set(error.value.context) == {"event", "occurred_at", "experiment_id", "limit"}
    assert error.value.context["event"] == event


def test_evidence_order_exact_duplicates_and_equivalent_cutoffs_are_stable():
    a, b = _reference("trial"), _reference("trial", "b")
    repeated = _experiment(
        "trial", decisions=(_decision(evidence=(b, a, a)), _decision(evidence=(a, b)))
    )
    canonical = _experiment("trial", decisions=(_decision(evidence=(a, b)),))
    first = summarize_decisions((repeated,), as_of=_at(4).astimezone(timezone(timedelta(hours=5))))
    second = summarize_decisions((canonical,), as_of=_at(4))
    assert first.model_dump_json() == second.model_dump_json()
    assert first.n_win == 1
    decision = first.rows[0].decision
    assert decision is not None and decision.evidence == (a, b)


def test_distinct_zero_denominators_are_null_not_zero():
    empty = summarize_decisions((), as_of=_at(3))
    pending = summarize_decisions((_experiment("pending"),), as_of=_at(3))
    assert (empty.observed_win_fraction, empty.observed_win_fraction_reason) == (
        None,
        "no_eligible_experiments",
    )
    assert (pending.completed_win_fraction, pending.completed_win_fraction_reason) == (
        None,
        "no_completed_experiments",
    )
    assert pending.observed_win_fraction == 0.0


def test_backfilled_registration_admits_earlier_facts():
    stop = ExperimentStop(occurred_at=_at(2), available_at=_at(2), reason="halted")
    win = TerminalDecision(
        occurred_at=_at(3),
        available_at=_at(4),
        rule_id="decision-rule",
        rule_version="1",
        outcome="win",
    )
    fields = dict(_experiment("imported", registered_on=10, posted_on=10)) | {
        "stops": (stop,),
        "decisions": (win,),
    }
    backfilled = PortfolioExperiment.model_validate(fields | {"backfilled": True})

    (row,) = summarize_decisions((backfilled,), as_of=_at(10)).rows
    assert (row.status, row.backfilled) == ("win", True)
    assert summarize_decisions((backfilled,), as_of=_at(9)).rows == ()

    recorded = PortfolioExperiment.model_validate(fields | {"backfilled": False})
    with pytest.raises(InvalidRequestError) as error:
        summarize_decisions((recorded,), as_of=_at(10))
    assert error.value.code == "portfolio.event.invalid_chronology"
    assert error.value.context["event"] == "decision"


def test_derived_decision_source_follows_the_visible_decision():
    from pydantic import ValidationError

    entry = _experiment(
        "trial",
        decisions=(_decision(posted_on=4),),
        decision_derived_from="run-1",
    )

    assert summarize_decisions((entry,), as_of=_at(4)).rows[0].decision_derived_from == "run-1"
    assert summarize_decisions((entry,), as_of=_at(3)).rows[0].decision_derived_from is None
    with pytest.raises(ValidationError):
        _experiment("trial", decision_derived_from="run-1")
    with pytest.raises(ValidationError):
        _experiment(
            "trial",
            decisions=(_decision(), _decision(version="2")),
            decision_derived_from="run-1",
        )
