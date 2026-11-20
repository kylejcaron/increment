"""Compare ship thresholds on evidence available at the original decision."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Annotated, Literal

from pydantic import Field

from increment.errors import InvalidRequestError, raiser, refusals
from increment.portfolio.ledger import (
    DecisionRow,
    DecisionSummary,
    _DeploymentStatus,
    _Record,
    _Text,
    _Time,
)

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "portfolio.replay.rule_change_unsupported": (
            "Change only the cutoff and give a changed cutoff a new rule version."
            " Keep the same rule name, score definition and guardrails."
        ),
        "portfolio.replay.evidence_mismatch": (
            "The archived score or guardrails for {experiment_id!r} do not match the original"
            " rule. Supply the facts the rule used at that decision."
        ),
        "portfolio.replay.ambiguous_evidence": (
            "More than one set of facts could be used to replay {experiment_id!r}."
            " Supply the exact facts the original rule used."
        ),
        "portfolio.replay.recommendation_mismatch": (
            "The original rule does not reproduce the recorded recommendation for"
            " {experiment_id!r}. Check the pinned rule and facts, not the later ship decision."
        ),
    },
)
_raise = raiser(_REFUSALS)

_Score = Annotated[float, Field(strict=True, allow_inf_nan=False)]
_Recommendation = Literal["ship", "no_ship"]
_Reason = Literal[
    "no_terminal_decision", "other_rule", "no_contemporaneous_evidence", "incomplete_evidence"
]


class _RuleInputs(_Record):
    rule_id: _Text
    score_id: _Text
    guardrails_id: _Text

    def _same_inputs(self, other: _RuleInputs) -> bool:
        return (
            self.rule_id == other.rule_id
            and self.score_id == other.score_id
            and self.guardrails_id == other.guardrails_id
        )


class ShipRule(_RuleInputs):
    """Recommend shipping when the score reaches the cutoff and guardrails pass."""

    version: _Text
    threshold: _Score


class ShipEvidence(_RuleInputs):
    """Archived inputs and recommendation for a specific final decision."""

    experiment_id: _Text
    decision_at: _Time
    available_at: _Time
    rule_version: _Text
    score: _Score | None
    guardrails_passed: bool | None
    original_recommendation: _Recommendation | None


class ReplayRow(_Record):
    """The two recommendations, or the missing facts, for one eligible experiment."""

    experiment_id: _Text
    original: _Recommendation | None
    proposed: _Recommendation | None
    reason: _Reason | None
    deployment_status: _DeploymentStatus


class ReplayReport(_Record):
    """Recommendation changes across the full eligible roster, not causal effects."""

    as_of: _Time
    old: ShipRule
    proposed: ShipRule
    rows: tuple[ReplayRow, ...]
    ship_to_ship: int
    ship_to_no_ship: int
    no_ship_to_ship: int
    no_ship_to_no_ship: int
    n_unevaluable: int


def _uses_old(row: DecisionRow, old: ShipRule) -> bool:
    decision = row.decision
    return (
        decision is not None
        and decision.rule_id == old.rule_id
        and decision.rule_version == old.version
    )


def _select_evidence(
    ledger: DecisionSummary, old: ShipRule, evidence: Iterable[ShipEvidence]
) -> dict[str, ShipEvidence]:
    decided_at = {
        row.experiment_id: row.decision.occurred_at
        for row in ledger.rows
        if row.decision is not None and _uses_old(row, old)
    }
    selected: dict[str, ShipEvidence] = {}
    for snapshot in evidence:
        experiment_id = snapshot.experiment_id
        if (
            decided_at.get(experiment_id) != snapshot.decision_at
            or snapshot.available_at > snapshot.decision_at
        ):
            continue
        if not old._same_inputs(snapshot) or snapshot.rule_version != old.version:
            _raise("portfolio.replay.evidence_mismatch", experiment_id=experiment_id)
        prior = selected.get(experiment_id)
        if prior is not None and prior != snapshot:
            _raise("portfolio.replay.ambiguous_evidence", experiment_id=experiment_id)
        selected[experiment_id] = snapshot
    return selected


def _evaluate(
    row: DecisionRow, old: ShipRule, proposed: ShipRule, facts: ShipEvidence | None
) -> tuple[_Recommendation | None, _Recommendation | None, _Reason | None]:
    if row.decision is None:
        return None, None, "no_terminal_decision"
    if not _uses_old(row, old):
        return None, None, "other_rule"
    if facts is None:
        return None, None, "no_contemporaneous_evidence"
    score = facts.score
    cleared = facts.guardrails_passed
    if score is None or cleared is None or facts.original_recommendation is None:
        return None, None, "incomplete_evidence"
    original = "ship" if cleared and score >= old.threshold else "no_ship"
    if original != facts.original_recommendation:
        _raise("portfolio.replay.recommendation_mismatch", experiment_id=row.experiment_id)
    return original, "ship" if cleared and score >= proposed.threshold else "no_ship", None


def compare_ship_rules(
    ledger: DecisionSummary, *, old: ShipRule, proposed: ShipRule, evidence: Iterable[ShipEvidence]
) -> ReplayReport:
    """Compare cutoffs on the same decision-time scores and guardrail results.

    Args:
        ledger: Complete eligible roster from :func:`summarize_decisions`.
        old: The original rule as archived, not the eventual deployment decision.
        proposed: The same rule with only the cutoff changed.
        evidence: Facts archived for the original decision, including its recommendation.

    Returns:
        ReplayReport: One row per eligible experiment and recommendation-change counts.
    """
    if not old._same_inputs(proposed) or (
        old.version == proposed.version and old.threshold != proposed.threshold
    ):
        _raise("portfolio.replay.rule_change_unsupported")
    selected = _select_evidence(ledger, old, evidence)
    rows: list[ReplayRow] = []
    transitions: Counter[tuple[_Recommendation | None, _Recommendation | None]] = Counter()
    for row in ledger.rows:
        original, new, reason = _evaluate(row, old, proposed, selected.get(row.experiment_id))
        transitions[original, new] += 1
        rows.append(
            ReplayRow(
                experiment_id=row.experiment_id,
                original=original,
                proposed=new,
                reason=reason,
                deployment_status=row.deployment_status,
            )
        )
    return ReplayReport(
        as_of=ledger.as_of,
        old=old,
        proposed=proposed,
        rows=tuple(rows),
        ship_to_ship=transitions["ship", "ship"],
        ship_to_no_ship=transitions["ship", "no_ship"],
        no_ship_to_ship=transitions["no_ship", "ship"],
        no_ship_to_no_ship=transitions["no_ship", "no_ship"],
        n_unevaluable=transitions[None, None],
    )
