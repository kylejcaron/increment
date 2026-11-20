"""Compare ship thresholds on the original complete decision roster."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

import pytest

from increment import portfolio
from increment.errors import InvalidRequestError

_REGISTERED = datetime(2025, 1, 1, tzinfo=UTC)
_DECIDED = datetime(2025, 2, 1, tzinfo=UTC)
_REVISED = datetime(2025, 3, 1, tzinfo=UTC)
_CUTOFF = datetime(2025, 4, 1, tzinfo=UTC)


def _rule(threshold: float, version: str = "original") -> portfolio.ShipRule:
    return portfolio.ShipRule(
        rule_id="revenue",
        version=version,
        score_id="expected-revenue-up-v1",
        guardrails_id="complaints-v1",
        threshold=threshold,
    )


def _registration(
    name: str, *, terminal: bool = True, version: str = "original", launched: bool = False
) -> portfolio.PortfolioExperiment:
    decision = portfolio.TerminalDecision(
        occurred_at=_DECIDED,
        available_at=_DECIDED,
        rule_id="revenue",
        rule_version=version,
        outcome="win",
    )
    return portfolio.PortfolioExperiment(
        experiment_id=name,
        intervention_class="checkout",
        registered_at=_REGISTERED,
        registration_available_at=_REGISTERED,
        rule_id="revenue",
        rule_version=version,
        decisions=(decision,) if terminal else (),
        deployments=(
            portfolio.DeploymentEvent(occurred_at=_REVISED, available_at=_REVISED, launched=True),
        )
        if launched
        else (),
    )


def _evidence(
    name: str,
    score: float | None,
    recommendation: Literal["ship", "no_ship"] | None,
    *,
    guards: bool | None = True,
    available: datetime = _DECIDED,
) -> portfolio.ShipEvidence:
    return portfolio.ShipEvidence(
        experiment_id=name,
        decision_at=_DECIDED,
        available_at=available,
        rule_id="revenue",
        rule_version="original",
        score_id="expected-revenue-up-v1",
        guardrails_id="complaints-v1",
        score=score,
        guardrails_passed=guards,
        original_recommendation=recommendation,
    )


def test_uses_decision_time_scores_not_latest_scores() -> None:
    ledger = portfolio.summarize_decisions((_registration("promo"),), as_of=_CUTOFF)
    report = portfolio.compare_ship_rules(
        ledger,
        old=_rule(0.95),
        proposed=_rule(0.9, "lower"),
        evidence=(
            _evidence("promo", 0.97, "ship", available=_REVISED),
            _evidence("promo", 0.93, "no_ship"),
        ),
    )
    (row,) = report.rows
    assert (row.original, row.proposed) == ("no_ship", "ship")
    assert (report.no_ship_to_ship, report.ship_to_ship) == (1, 0)


def test_tightening_changes_recommendation_not_the_observed_launch() -> None:
    ledger = portfolio.summarize_decisions(
        (
            _registration("launched", launched=True),
            _registration("guard-failed"),
            _registration("equal"),
        ),
        as_of=_CUTOFF,
    )
    report = portfolio.compare_ship_rules(
        ledger,
        old=_rule(0.9),
        proposed=_rule(0.95, "higher"),
        evidence=(
            _evidence("launched", 0.93, "ship"),
            _evidence("guard-failed", 0.99, "no_ship", guards=False),
            _evidence("equal", 0.95, "ship"),
        ),
    )
    rows = {row.experiment_id: row for row in report.rows}
    assert (rows["launched"].original, rows["launched"].proposed) == ("ship", "no_ship")
    assert rows["launched"].deployment_status == "launched"
    assert (report.ship_to_no_ship, report.no_ship_to_no_ship, report.ship_to_ship) == (1, 1, 1)


def test_unevaluable_experiments_remain_in_the_eligible_roster() -> None:
    ledger = portfolio.summarize_decisions(
        (
            _registration("no-terminal", terminal=False),
            _registration("missing-guard"),
            _registration("other-rule", version="earlier"),
            _registration("late-only"),
        ),
        as_of=_CUTOFF,
    )
    report = portfolio.compare_ship_rules(
        ledger,
        old=_rule(0.95),
        proposed=_rule(0.9, "lower"),
        evidence=(
            _evidence("missing-guard", 0.8, "no_ship", guards=None),
            _evidence("late-only", 0.99, "ship", available=_REVISED),
        ),
    )
    assert report.n_unevaluable == 4
    assert {row.experiment_id: row.reason for row in report.rows} == {
        "late-only": "no_contemporaneous_evidence",
        "missing-guard": "incomplete_evidence",
        "no-terminal": "no_terminal_decision",
        "other-rule": "other_rule",
    }
    assert all(row.original is None and row.proposed is None for row in report.rows)


def test_a_changed_guardrail_is_not_a_threshold_change() -> None:
    ledger = portfolio.summarize_decisions((), as_of=_CUTOFF)
    changed = _rule(0.9, "lower").model_copy(update={"guardrails_id": "different"})
    with pytest.raises(InvalidRequestError) as caught:
        portfolio.compare_ship_rules(ledger, old=_rule(0.95), proposed=changed, evidence=())
    assert caught.value.code == "portfolio.replay.rule_change_unsupported"


@pytest.mark.parametrize(
    "defect,reason",
    [
        ("original", "recommendation_mismatch"),
        ("key", "evidence_mismatch"),
        ("conflict", "ambiguous_evidence"),
    ],
)
def test_cannot_replay_an_inconsistent_archive(defect: str, reason: str) -> None:
    ledger = portfolio.summarize_decisions((_registration("promo"),), as_of=_CUTOFF)
    original = _evidence("promo", 0.93, "no_ship")
    if defect == "original":
        evidence = (_evidence("promo", 0.93, "ship"),)
    elif defect == "key":
        evidence = (original.model_copy(update={"score_id": "different"}),)
    else:
        evidence = (original, _evidence("promo", 0.91, "no_ship"))
    with pytest.raises(InvalidRequestError) as caught:
        portfolio.compare_ship_rules(
            ledger, old=_rule(0.95), proposed=_rule(0.9, "lower"), evidence=evidence
        )
    assert caught.value.code == f"portfolio.replay.{reason}"
