"""The outcome-free family and bounded exchange between scan consumers."""

import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import pytest

from increment.errors import CodedError
from increment.semantics.interaction_scan import (
    AssignmentEvidenceRef,
    CapturedAssignmentPair,
    CapturedPair,
    ConfiguredExperiment,
    ConfiguredFactorLaw,
    ConfiguredInteractionFamily,
    ConfiguredJointLaw,
    ConfiguredJointStudy,
    ConfiguredPairKey,
    ConfiguredPairStudy,
    ConfiguredSetKey,
    ConfiguredSetStudy,
    ExperimentIdentity,
    FocalStudy,
    InteractionCombination,
    InteractionInventory,
    InteractionScan,
    InteractionScanPlan,
    InventoryEntry,
    MetricIssue,
    ObservedInventory,
    PairDetail,
    PairEvidenceRef,
    PairInput,
    PairKey,
    ResolvedConfiguredAssignment,
    ScanCandidate,
    ScanCapture,
    ScanCellCounts,
    ScanReason,
    ScanRow,
    UnavailablePair,
    UnresolvedScanCandidate,
    freeze_interaction_scan,
)
from increment.semantics.overlap import (
    CELL_IDS,
    DELIVERY_KEYS,
    FEED_ROLES,
    GATE_KEYS,
    JointAssignmentEvidence,
    OverlapCapture,
    OverlapDeliveryCount,
    OverlapEvidence,
    OverlapFactor,
    OverlapFeed,
    OverlapLaw,
    OverlapMetric,
    OverlapMomentCell,
    OverlapStudy,
    overlap_digest,
)

ENTRY = datetime(2026, 1, 2, tzinfo=UTC)
START = ENTRY + timedelta(days=1)
END = START + timedelta(days=7)
LOOK = END + timedelta(days=1)


def inventory_entry(
    experiment_id: str, *, active_from: datetime = ENTRY, active_until: datetime = END
) -> InventoryEntry:
    return InventoryEntry(
        identity=ExperimentIdentity(
            target=f"target-{experiment_id}", experiment_id=experiment_id, revision="r1"
        ),
        archive_sha256="a" * 64,
        unit_namespace="account",
        active_from=active_from,
        active_until=active_until,
        arms=("off", "on"),
        display_name="Same name",
        reasons=(),
    )


FOCAL = FocalStudy(
    entry=inventory_entry("search"),
    population_id="eligible-accounts",
    eligibility_rule_sha256="b" * 64,
    enrollment_rule_sha256="c" * 64,
    target="jointly_eligible",
)
SAVE = OverlapMetric(
    name="save",
    unit="probability",
    definition_sha256="d" * 64,
    kind="binary_mean",
    role="primary",
    better="higher",
)


def declared_inventory(*entries: InventoryEntry) -> InteractionInventory:
    return InteractionInventory(
        universe_id="search-rollouts",
        source_id="allocation-history",
        version="roster-r8",
        digest="e" * 64,
        covered_from=ENTRY,
        complete_through=END,
        frozen_at=ENTRY - timedelta(days=1),
        coverage="complete",
        entries=entries,
    )


def freeze(
    inventory: InteractionInventory,
    *,
    metrics: tuple[OverlapMetric, ...] = (SAVE,),
    end: datetime = END,
    cutoff: datetime = LOOK,
) -> InteractionScanPlan:
    return freeze_interaction_scan(
        inventory=inventory,
        focal=FOCAL,
        metrics=metrics,
        entry_open=ENTRY,
        start=START,
        end=end,
        cutoff=cutoff,
        alpha=0.05,
    )


def observed_inventory(
    inventory: InteractionInventory, *, cutoff: datetime = LOOK
) -> ObservedInventory:
    return ObservedInventory(
        universe_id=inventory.universe_id,
        source_id=inventory.source_id,
        version=inventory.version,
        digest=inventory.digest,
        covered_from=inventory.covered_from,
        complete_through=inventory.complete_through,
        cutoff=cutoff,
        coverage=inventory.coverage,
        entries=inventory.entries,
    )


def test_frozen_family_uses_stable_keys_not_names_order_or_available_pairs():
    cards, tips = inventory_entry("cards"), inventory_entry("tips")
    plan = freeze(declared_inventory(tips, FOCAL.entry, cards))
    renamed_cards = cards.model_copy(update={"display_name": "Cards, renamed"})
    reordered = freeze(declared_inventory(renamed_cards, tips, FOCAL.entry))
    assert plan.plan_id == reordered.plan_id
    assert plan.family_id == reordered.family_id
    assert plan.family_size == 6
    members = []
    for member in plan.family_members:
        assert isinstance(member.pair, PairKey)
        members.append((member.pair.candidate.experiment_id, member.metric, member.contrast))
    assert members == [
        ("cards", "save", "focal_given_other_off"),
        ("cards", "save", "focal_given_other_on"),
        ("cards", "save", "interaction"),
        ("tips", "save", "focal_given_other_off"),
        ("tips", "save", "focal_given_other_on"),
        ("tips", "save", "interaction"),
    ]

    third = inventory_entry("filters").model_copy(update={"reasons": ("unsupported_arms",)})
    expanded = freeze(declared_inventory(tips, cards, third))
    assert expanded.family_size == 9
    assert expanded.candidates[1].reasons == (ScanReason(code="unsupported_arms"),)
    reason = ScanReason(code="pair_evidence_missing")
    captured = ScanCapture(
        plan=expanded,
        observed_inventory=observed_inventory(expanded.inventory),
        coverage="complete",
        pairs=tuple(
            PairInput(candidate=candidate, value=UnavailablePair(reasons=(reason,)))
            for candidate in expanded.candidates
        ),
    )
    assert captured.pairs[1].value.kind == "unavailable"
    assert captured.plan.family_size == 9 and not captured.no_candidates


def test_half_open_overlap_keeps_incompatible_candidates_but_not_touching_windows():
    before = inventory_entry("before", active_from=ENTRY, active_until=START)
    after = inventory_entry("after", active_from=END, active_until=LOOK)
    late = inventory_entry("late", active_from=START)
    old = inventory_entry("switch", active_until=START)
    new = old.model_copy(
        update={"identity": old.identity.model_copy(update={"revision": "r2"}), "active_until": END}
    )
    plan = freeze(declared_inventory(after, late, old, before, new))
    candidates = []
    for candidate in plan.candidates:
        assert isinstance(candidate, ScanCandidate)
        candidates.append((candidate.entry.identity.experiment_id, candidate.reasons))
    assert candidates == [
        ("late", (ScanReason(code="incompatible_window"),)),
        ("switch", (ScanReason(code="allocation_switch"),)),
    ]


def test_only_observed_complete_scope_can_certify_no_candidates():
    inventory = declared_inventory()
    plan = freeze(inventory)
    assert plan.roster_coverage == "complete"
    assert plan.family_members == () and plan.family_size == 0
    missing = ScanCapture(plan=plan, observed_inventory=None, coverage="not_captured", pairs=())
    assert not missing.no_candidates

    observed = observed_inventory(inventory)
    checked = ScanCapture(plan=plan, observed_inventory=observed, coverage="complete", pairs=())
    assert checked.no_candidates

    late = freeze(inventory.model_copy(update={"frozen_at": ENTRY}))
    assert late.roster_coverage == "partial"
    with pytest.raises(CodedError) as caught:
        ScanCapture(plan=late, observed_inventory=observed, coverage="complete", pairs=())
    assert caught.value.context == {"field": "coverage", "reason": "unproved_complete"}

    drifted = observed.model_copy(update={"entries": (inventory_entry("surprise"),)})
    with pytest.raises(CodedError) as drift:
        ScanCapture(plan=plan, observed_inventory=drifted, coverage="complete", pairs=())
    assert drift.value.context == {"field": "coverage", "reason": "unproved_complete"}

    absent = freeze(
        InteractionInventory(
            universe_id=inventory.universe_id, source_id=inventory.source_id, entries=()
        )
    )
    assert absent.roster_coverage == "not_captured"
    assert not ScanCapture(
        plan=absent, observed_inventory=observed, coverage="partial", pairs=()
    ).no_candidates


def test_scan_identity_binds_revision_source_metric_definition_window_and_look():
    cards = inventory_entry("cards")
    inventory = declared_inventory(cards)
    plan = freeze(inventory)
    assert all(
        alternate.plan_id != plan.plan_id and alternate.family_id != plan.family_id
        for alternate in (
            freeze(
                declared_inventory(
                    cards.model_copy(
                        update={"identity": cards.identity.model_copy(update={"revision": "r3"})}
                    )
                )
            ),
            freeze(inventory.model_copy(update={"version": "roster-r9"})),
            freeze(inventory, metrics=(SAVE.model_copy(update={"definition_sha256": "f" * 64}),)),
            freeze(inventory, end=END - timedelta(days=1)),
            freeze(inventory, cutoff=LOOK + timedelta(seconds=1)),
        )
    )
    different_unit = SAVE.model_copy(update={"name": "units", "definition_sha256": "0" * 64})
    assert [
        member.metric for member in freeze(inventory, metrics=(SAVE, different_unit)).family_members
    ] == ["units", "units", "units", "save", "save", "save"]


def test_refuses_duplicate_identities_invalid_time_and_a_mixed_look():
    cards = inventory_entry("cards")
    with pytest.raises(CodedError) as duplicate:
        declared_inventory(cards, cards.model_copy(update={"display_name": "Alias"}))
    assert duplicate.value.code == "overlap.scan.invalid"
    assert duplicate.value.context == {"field": "entries", "reason": "duplicate_identity"}
    with pytest.raises(CodedError) as invalid:
        freeze(declared_inventory(cards), cutoff=END - timedelta(seconds=1))
    assert invalid.value.context == {"field": "cutoff", "reason": "cutoff_before_end"}
    with pytest.raises(CodedError) as naive:
        freeze(declared_inventory(cards), cutoff=LOOK.replace(tzinfo=None))
    assert naive.value.context == {"field": "cutoff", "reason": "invalid_value"}

    plan = freeze(declared_inventory())
    observed = observed_inventory(plan.inventory, cutoff=LOOK + timedelta(seconds=1))
    with pytest.raises(CodedError) as mixed:
        ScanCapture(plan=plan, observed_inventory=observed, coverage="partial", pairs=())
    assert mixed.value.code == "overlap.scan.cutoff_mismatch"
    assert mixed.value.context == {
        "expected_cutoff": "2026-01-11T00:00:00.000000Z",
        "actual_cutoff": "2026-01-11T00:00:01.000000Z",
    }


@pytest.fixture(scope="module")
def restored_pair() -> tuple[InteractionScanPlan, OverlapEvidence]:
    fixture = Path(__file__).parent / "fixtures" / "overlap" / "contract_v1.json"
    raw = json.loads(fixture.read_text(encoding="utf-8"))
    evidence = OverlapEvidence.from_json(
        raw["wire"], expected_sha256=raw["evidence"]["evidence_sha256"]
    )
    pair = evidence.plan

    def entry(factor: OverlapFactor, digest: str) -> InventoryEntry:
        return InventoryEntry(
            identity=ExperimentIdentity(
                target=factor.target, experiment_id=factor.experiment, revision=factor.revision
            ),
            archive_sha256=digest,
            unit_namespace=pair.unit_namespace,
            active_from=pair.entry_open,
            active_until=pair.end,
            arms=(factor.off, factor.on),
            display_name=factor.experiment,
        )

    focal = FocalStudy(
        entry=entry(pair.a, pair.law.archive_sha256[0]),
        population_id=pair.population_id,
        eligibility_rule_sha256=pair.eligibility_rule_sha256,
        enrollment_rule_sha256=pair.enrollment_rule_sha256,
        target=pair.target,
    )
    other = entry(pair.b, pair.law.archive_sha256[1])
    scan_plan = freeze_interaction_scan(
        inventory=declared_inventory(focal.entry, other).model_copy(
            update={
                "frozen_at": pair.registered_at,
                "covered_from": pair.entry_open,
                "complete_through": pair.end,
            }
        ),
        focal=focal,
        metrics=pair.metrics,
        entry_open=pair.entry_open,
        start=pair.start,
        end=pair.end,
        cutoff=evidence.capture.cutoff,
        alpha=pair.alpha,
    )
    return scan_plan, evidence


def test_restored_pair_evidence_cannot_be_carried_into_a_later_look(restored_pair):
    plan, evidence = restored_pair
    scope = plan.scope.model_copy(update={"cutoff": plan.scope.cutoff + timedelta(seconds=1)})
    scan_plan = plan.model_copy(update={"scope": scope})
    matched = PairInput(
        candidate=scan_plan.candidates[0], value=CapturedPair(evidence=evidence, focal_side="A")
    )
    with pytest.raises(CodedError) as mixed:
        ScanCapture(
            plan=scan_plan, observed_inventory=None, coverage="not_captured", pairs=(matched,)
        )
    assert mixed.value.code == "overlap.scan.cutoff_mismatch"
    assert mixed.value.context == {
        "expected_cutoff": "2026-01-01T00:00:12.000000Z",
        "actual_cutoff": "2026-01-01T00:00:11.000000Z",
    }


def test_exchange_requires_exact_metric_issues_without_dropping_compatible_siblings(restored_pair):
    plan, evidence = restored_pair
    planned_metrics = tuple(
        metric.model_copy(update={"definition_sha256": "9" * 64})
        if metric.name == "orders"
        else metric
        for metric in plan.metrics
    )
    plan = plan.model_copy(update={"metrics": (*planned_metrics, SAVE)})
    candidate = plan.candidates[0]
    missing = ScanReason(code="metric_missing")
    mismatch = ScanReason(code="metric_mismatch")
    issues = (
        MetricIssue(metric="orders", reasons=(mismatch,)),
        MetricIssue(metric="save", reasons=(missing,)),
    )
    captured = CapturedPair(evidence=evidence, focal_side="A", metric_issues=issues)
    capture = ScanCapture(
        plan=plan,
        observed_inventory=None,
        coverage="not_captured",
        pairs=(PairInput(candidate=candidate, value=captured),),
    )
    assert capture.pairs[0].value == captured
    assert plan.family_size == 9

    for incorrect in ((), (*issues, MetricIssue(metric="complaint", reasons=(missing,)))):
        submitted = captured.model_copy(update={"metric_issues": incorrect})
        with pytest.raises(CodedError) as caught:
            ScanCapture(
                plan=plan,
                observed_inventory=None,
                coverage="not_captured",
                pairs=(PairInput(candidate=candidate, value=submitted),),
            )
        assert caught.value.code == "overlap.scan.invalid"
        assert caught.value.context == {"field": "metric_issues", "reason": "metric_issue_mismatch"}


@pytest.mark.parametrize("mismatch", [None, "orientation", "candidate"])
def test_capture_binds_restored_evidence_to_its_oriented_pair(restored_pair, mismatch):
    plan, evidence = restored_pair
    original_focal = plan.scope.focal
    focal_b = original_focal.model_copy(update={"entry": plan.candidates[0].entry})
    scope_b = plan.scope.model_copy(update={"focal": focal_b})
    inventory = plan.inventory
    if mismatch == "candidate":
        other = original_focal.entry.model_copy(
            update={
                "identity": original_focal.entry.identity.model_copy(
                    update={"revision": "unrelated"}
                )
            }
        )
        inventory = inventory.model_copy(update={"entries": (focal_b.entry, other)})
    reversed_plan = plan.model_copy(update={"scope": scope_b, "inventory": inventory})
    captured_pair = CapturedPair(
        evidence=evidence, focal_side="A" if mismatch == "orientation" else "B"
    )
    pairs = (PairInput(candidate=reversed_plan.candidates[0], value=captured_pair),)
    if mismatch is None:
        capture = ScanCapture(
            plan=reversed_plan, observed_inventory=None, coverage="not_captured", pairs=pairs
        )
        assert capture.pairs[0].value == captured_pair
    else:
        with pytest.raises(CodedError) as caught:
            ScanCapture(
                plan=reversed_plan, observed_inventory=None, coverage="not_captured", pairs=pairs
            )
        assert caught.value.code == "overlap.scan.invalid"
        assert caught.value.context == {"field": "pairs", "reason": "pair_identity_mismatch"}


@pytest.mark.parametrize("replacement", ["archive", "exclusion"])
def test_partial_exchange_keeps_frozen_assignment_and_exclusions(replacement):
    entry = inventory_entry("cards").model_copy(update={"reasons": ("same_layer",)})
    plan = freeze(declared_inventory(entry))
    observed_entry = entry.model_copy(update={"archive_sha256": "9" * 64})
    observed = observed_inventory(declared_inventory(observed_entry))
    value = UnavailablePair(reasons=(ScanReason(code="roster_drift"),))

    frozen = plan.candidates[0]
    renamed = frozen.model_copy(
        update={"entry": entry.model_copy(update={"display_name": "New display name"})}
    )
    current = ScanCapture(
        plan=plan,
        observed_inventory=observed,
        coverage="partial",
        pairs=(PairInput(candidate=renamed, value=value),),
    )
    assert current.pairs[0].candidate.reasons == (ScanReason(code="same_layer"),)

    substituted = (
        plan.candidates_for(observed)[0]
        if replacement == "archive"
        else frozen.model_copy(update={"reasons": ()})
    )
    with pytest.raises(CodedError) as caught:
        ScanCapture(
            plan=plan,
            observed_inventory=observed,
            coverage="partial",
            pairs=(PairInput(candidate=substituted, value=value),),
        )
    assert caught.value.code == "overlap.scan.invalid"
    assert caught.value.context == {"field": "candidates", "reason": "frozen_candidate_mismatch"}


def test_renderer_receives_numeric_nulls_and_cell_specific_reason(restored_pair):
    plan, evidence = restored_pair
    candidate = plan.candidates[0]
    observed = observed_inventory(plan.inventory, cutoff=plan.scope.cutoff)
    pair = PairInput(candidate=candidate, value=CapturedPair(evidence=evidence, focal_side="A"))
    captured = ScanCapture(
        plan=plan, observed_inventory=observed, coverage="complete", pairs=(pair,)
    )
    ref = PairEvidenceRef(
        study_id=evidence.plan.study_id,
        generation_id=evidence.capture.generation_id,
        evidence_sha256=evidence.evidence_sha256,
        plan_sha256=evidence.plan.plan_sha256,
        family_sha256=evidence.plan.family_sha256,
    )
    rows = []
    for key in plan.family_members:
        empty_cells = {
            "focal_given_other_off": ("00",),
            "focal_given_other_on": ("11",),
            "interaction": ("00", "11"),
        }[key.contrast]
        counts = tuple(
            ScanCellCounts(
                cell=cell.cell,
                n_assigned=cell.n_assigned,
                n_observed=cell.n_observed,
                n_missing=cell.n_missing,
                n_pending=cell.n_pending,
            )
            for cell in evidence.cells
            if cell.metric == key.metric and cell.cell in empty_cells
        )
        rows.append(
            ScanRow(
                key=key,
                estimate=None,
                se=None,
                df=None,
                lower=None,
                upper=None,
                availability="unavailable",
                reasons=tuple(ScanReason(code="empty_cell", cell=count.cell) for count in counts),
                cells=counts,
                evidence_sha256=ref.evidence_sha256,
                decision=None,
            )
        )
    scan = InteractionScan(
        plan=plan,
        capture_id=captured.capture_id,
        observed_inventory=captured.observed_inventory,
        coverage=captured.coverage,
        rows=tuple(rows),
        details=(
            PairDetail(
                candidate=candidate,
                status="captured",
                reasons=(),
                focal_side="A",
                evidence=ref,
                eligibility_counts=evidence.eligibility_counts,
                gate_counts=evidence.gate_counts,
                delivery_counts=evidence.delivery_counts,
                cells=evidence.cells,
            ),
        ),
    )
    direct = next(
        row for row in scan.rows if row.key.metric == "orders" and row.key.contrast == "interaction"
    )
    assert {cell.cell: cell.n_assigned for cell in direct.cells} == {"00": 0, "11": 0}
    assert direct.model_dump(
        mode="json", include={"estimate", "se", "df", "lower", "upper", "reasons"}
    ) == {
        "estimate": None,
        "se": None,
        "df": None,
        "lower": None,
        "upper": None,
        "reasons": [{"cell": "00", "code": "empty_cell"}, {"cell": "11", "code": "empty_cell"}],
    }


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _assignment(experiment: ConfiguredExperiment) -> ResolvedConfiguredAssignment:
    assert experiment.assignment is not None
    return experiment.assignment


_CONFIGURED_START = datetime(2026, 1, 15, tzinfo=UTC)
_CONFIGURED_END = _CONFIGURED_START + timedelta(days=7)


def _configured_experiments(
    metric_counts: tuple[int, ...],
    *,
    unavailable: str | None,
    missing_archive: str | None,
    unbounded: str | None,
) -> tuple[ConfiguredExperiment, ...]:
    metrics = (
        SAVE.model_copy(update={"role": "secondary"}),
        OverlapMetric(
            name="units",
            definition_sha256="f" * 64,
            kind="mean",
            unit="orders",
            role="secondary",
            better="higher",
        ),
    )
    experiments = []
    for index, count in enumerate(metric_counts):
        name = chr(ord("A") + index)
        opening = datetime(2026, 1, 1 + 2 * index, tzinfo=UTC)
        entry = inventory_entry(name, active_from=opening, active_until=_CONFIGURED_END).model_copy(
            update={"archive_sha256": _digest(f"original archive {name}"), "display_name": name}
        )
        assert entry.archive_sha256 is not None
        factor = OverlapFactor(
            target=entry.identity.target,
            experiment=name,
            revision="r1",
            off="off",
            on="on",
            off_weight=100,
            on_weight=300,
            arm_draw_id=f"draw-{name}",
            layer=None,
        )
        assignment = ResolvedConfiguredAssignment(
            entry=entry,
            admission_open=opening,
            law=ConfiguredFactorLaw(
                factor=factor,
                archive_sha256=entry.archive_sha256,
                origin="external",
                gate_basis="preassigned_roster",
                admission="both_guaranteed",
                rule_source_id=f"original-policy-{name}",
                rule_version=f"version-{name}",
                independence_ref="original-independent-draws",
            ),
            population_id=f"focal-population-{name}",
            eligibility_rule_sha256="b" * 64,
            enrollment_rule_sha256="c" * 64,
            target="jointly_eligible",
        )
        reasons = (ScanReason(code="unsupported_design"),) if name == unavailable else ()
        if name == missing_archive:
            reasons = (*reasons, ScanReason(code="archive_missing"))
        experiments.append(
            ConfiguredExperiment(
                name=name,
                definition_sha256=_digest(f"saved declaration {name}"),
                unit_namespace="account",
                archive_entry=None if name == missing_archive else entry,
                assignment=None if name == missing_archive else assignment,
                start=_CONFIGURED_START,
                end=None if name == unbounded else _CONFIGURED_END,
                alpha=0.01 if name == "B" else 0.05,
                metrics=metrics[:count],
                metric_roles=(("save", "primary"), ("units", "guardrail")),
                unsupported_metrics=(("ratio", "unsupported_metric"),) if count == 0 else (),
                reasons=reasons,
            )
        )
    return tuple(experiments)


def _configured_pair(
    focal: ConfiguredExperiment, candidate: ConfiguredExperiment
) -> ConfiguredPairStudy:
    resolved = tuple(item.assignment for item in (focal, candidate) if item.assignment is not None)
    ordered = tuple(sorted(resolved, key=lambda item: item.entry.identity.sort_key))
    entry_open = max(item.admission_open for item in ordered) if len(ordered) == 2 else None
    population = "pair-population-" + "-".join(sorted((focal.name, candidate.name)))
    reasons = tuple(dict.fromkeys((*focal.reasons, *candidate.reasons)))
    if not focal.metrics:
        reasons = (*reasons, ScanReason(code="unsupported_metrics"))
    if focal.end is None:
        reasons = (*reasons, ScanReason(code="missing_fixed_horizon"))
    study = None
    if not reasons:
        assert entry_open is not None
        study = OverlapStudy(
            study_id=overlap_digest(
                "study",
                {
                    "population": population,
                    "metrics": [metric.definition_sha256 for metric in focal.metrics],
                },
            ),
            unit_namespace="account",
            population_id=population,
            eligibility_rule_sha256=_digest(f"{population} eligibility"),
            enrollment_rule_sha256=_digest(f"{population} enrollment"),
            entry_open=entry_open,
            start=_CONFIGURED_START,
            end=_CONFIGURED_END,
            target="jointly_eligible",
            a=ordered[0].law.factor,
            b=ordered[1].law.factor,
            law=OverlapLaw(
                scheme="independent_unit_bernoulli",
                origin="external",
                archive_sha256=(
                    ordered[0].law.archive_sha256,
                    ordered[1].law.archive_sha256,
                ),
                gate_basis="preassigned_roster",
                admission="both_guaranteed",
                rule_source_id=f"combined-{population}",
                rule_version="original-policy-versions",
                serving_barrier_id=f"checked-{population}",
            ),
            metrics=focal.metrics,
        )
    key = None
    if focal.archive_entry is not None and candidate.archive_entry is not None:
        key = PairKey(
            universe_id="configured-experiments",
            source_id="shared-history",
            focal=focal.archive_entry.identity,
            candidate=candidate.archive_entry.identity,
        )
    return ConfiguredPairStudy(
        declaration=ConfiguredPairKey(
            universe_id="configured-experiments",
            source_id="shared-history",
            focal=focal.ref,
            candidate=candidate.ref,
        ),
        key=key,
        entry_open=entry_open,
        study=study,
        reasons=reasons,
    )


def _configured_set(configured: tuple[ConfiguredExperiment, ...]) -> ConfiguredSetStudy:
    focal = configured[0]
    request = ConfiguredSetKey(
        focal=focal.ref, candidates=tuple(item.ref for item in configured[1:])
    )
    resolved = tuple(item.assignment for item in configured if item.assignment is not None)
    entry_open = (
        max(item.admission_open for item in resolved) if len(resolved) == len(configured) else None
    )
    population = "set-population-" + "-".join(item.name for item in configured)
    declaration: InteractionCombination | ConfiguredSetKey = request
    study = None
    reasons = tuple(reason for item in configured for reason in item.reasons)
    if len(resolved) == len(configured):
        declaration = InteractionCombination(
            candidates=tuple(item.entry.identity for item in resolved[1:]),
            joint_assignment="independent_unit_bernoulli",
        )
        assert entry_open is not None
        study = ConfiguredJointStudy(
            study_id=f"joint-study-{population}",
            unit_namespace="account",
            population_id=population,
            eligibility_rule_sha256=_digest(f"{population} eligibility"),
            enrollment_rule_sha256=_digest(f"{population} enrollment"),
            entry_open=entry_open,
            start=_CONFIGURED_START,
            end=_CONFIGURED_END,
            target="jointly_eligible",
            factors=tuple(item.law.factor for item in resolved),
            law=ConfiguredJointLaw(
                scheme="independent_unit_bernoulli",
                origin="external",
                archive_sha256=tuple(item.law.archive_sha256 for item in resolved),
                gate_basis="preassigned_roster",
                admission="both_guaranteed",
                rule_source_id=f"combined-{population}",
                rule_version="original-policy-versions",
                serving_barrier_id=f"checked-{population}",
            ),
            metrics=focal.metrics,
        )
    return ConfiguredSetStudy(
        request=request,
        focal=focal.archive_entry.identity if focal.archive_entry is not None else None,
        declaration=declaration,
        entry_open=entry_open,
        study=study,
        reasons=reasons,
    )


def _configured_registry(
    metric_counts: tuple[int, ...] = (2, 2, 2, 2),
    *,
    unavailable: str | None = None,
    missing_archive: str | None = None,
    unbounded: str | None = None,
    requested: tuple[tuple[str, ...], ...] = (),
) -> ConfiguredInteractionFamily:
    experiments = _configured_experiments(
        metric_counts,
        unavailable=unavailable,
        missing_archive=missing_archive,
        unbounded=unbounded,
    )
    by_name = {item.name: item for item in experiments}
    return ConfiguredInteractionFamily(
        source_id="shared-history",
        universe_id="configured-experiments",
        unit_namespace="account",
        definitions_sha256="1" * 64,
        mapping_sha256="2" * 64,
        cutoff=_CONFIGURED_END + timedelta(days=1),
        covered_from=datetime(2025, 10, 1, tzinfo=UTC),
        complete_through=_CONFIGURED_END,
        experiments=experiments,
        pair_studies=tuple(
            _configured_pair(focal, candidate)
            for focal in experiments
            for candidate in experiments
            if focal != candidate
        ),
        set_studies=tuple(
            _configured_set(tuple(by_name[name] for name in names)) for names in requested
        ),
    )


def _unavailable_pairs(plan: InteractionScanPlan) -> tuple[PairInput, ...]:
    return tuple(
        PairInput(
            candidate=candidate,
            value=UnavailablePair(reasons=(ScanReason(code="pair_evidence_missing"),)),
        )
        for candidate in plan.candidates
    )


def _assignment_evidence(study: OverlapStudy, cutoff: datetime) -> JointAssignmentEvidence:
    return JointAssignmentEvidence(
        study=study,
        metric_complete_through=tuple((metric.name, study.end) for metric in study.metrics),
        capture=OverlapCapture(
            generation_id="bounded-source-generation",
            origin=study.law.origin,
            law_sha256=study.law_sha256,
            archive_sha256=study.law.archive_sha256,
            cutoff=cutoff,
            feeds=tuple(
                OverlapFeed(
                    role=role,
                    source_id=f"history-{role}",
                    version="original-content-version",
                    recipe_sha256="3" * 64,
                    covered_from=study.entry_open,
                    complete_through=study.end,
                )
                for role in FEED_ROLES
            ),
        ),
        eligibility_counts=(0, 0, 0, 4),
        gate_counts=(4, *(0 for _ in GATE_KEYS[1:])),
        delivery_counts=tuple(
            OverlapDeliveryCount(
                cell=cell,
                factor=factor,
                n_without_delivery=0,
                n_matching=0 if cell == "outside_target" else 1,
                n_inconsistent=0,
            )
            for cell, factor in DELIVERY_KEYS
        ),
        cells=tuple(
            OverlapMomentCell.model_validate(
                {
                    "metric": metric.name,
                    "cell": cell,
                    "n_assigned": 1,
                    "n_observed": 1,
                    "n_missing": 0,
                    "n_pending": 0,
                    "n_success": 0 if metric.kind == "binary_mean" else None,
                    "anchor": 0.0 if metric.kind == "binary_mean" else float(index),
                    "residual_sum": {"coefficient": "0", "exponent": 0},
                    "m2": 0.0,
                }
            )
            for metric in study.metrics
            for index, cell in enumerate(CELL_IDS)
        ),
    )


@pytest.mark.parametrize(
    ("metric_counts", "protected", "local"),
    [((2, 2, 2, 2), 72, (18, 18, 18, 18)), ((1, 2, 2, 2), 63, (9, 18, 18, 18))],
)
def test_configured_pair_budget_is_global_and_preserves_local_views(
    metric_counts, protected, local
):
    family = _configured_registry(metric_counts)
    plans = tuple(family.plan_for(name) for name in ("A", "B", "C", "D"))
    assert tuple(plan.family_size for plan in plans) == local
    assert {plan.adjustment_size for plan in plans} == {protected}
    assert len(family.family_members) == protected
    assert family.family_members is family.family_members
    assert {plan.adjustment_family_id for plan in plans} == {family.adjustment_family_id}
    assert {plan.scope.alpha for plan in plans} == {0.01}
    assert family.experiment_for("A").alpha == 0.05
    assert family.experiment_for("B").alpha == 0.01
    assert all(
        metric.role == "secondary" and metric.margin_abs == 0
        for plan in plans
        for metric in plan.metrics
    )
    assert family.experiment_for("A").metric_roles == (("save", "primary"), ("units", "guardrail"))


def test_configured_pair_identity_ignores_presentation_and_registry_order():
    family = _configured_registry()
    renamed = []
    for item in reversed(family.experiments):
        assignment = _assignment(item)
        entry = assignment.entry.model_copy(update={"display_name": f"Renamed {item.name}"})
        renamed.append(
            item.model_copy(
                update={
                    "archive_entry": entry,
                    "assignment": assignment.model_copy(update={"entry": entry}),
                }
            )
        )
    reordered = family.model_copy(
        update={
            "experiments": tuple(renamed),
            "pair_studies": tuple(reversed(family.pair_studies)),
        }
    )
    assert reordered.adjustment_family_id == family.adjustment_family_id
    assert reordered.family_members == family.family_members
    assert reordered.plan_for("A").plan_id == family.plan_for("A").plan_id
    a, b = (_assignment(family.experiment_for(name)).entry.identity for name in ("A", "B"))
    forward, reverse = family.study_for(a, b), family.study_for(b, a)
    assert forward is not None and reverse is not None
    assert (forward.population_id, forward.a, forward.b) == (
        reverse.population_id,
        reverse.a,
        reverse.b,
    )
    original = _assignment(family.experiment_for("A")).law
    assert (original.rule_source_id, original.rule_version) == ("original-policy-A", "version-A")


def test_unavailable_configured_design_and_unsupported_metric_keep_requested_slots():
    family = _configured_registry(unavailable="D")
    plan = family.plan_for("A")
    assert plan.adjustment_size == 72 and plan.family_size == 18
    candidate = plan.candidates[-1]
    assert isinstance(candidate, ScanCandidate)
    assert candidate.reasons == (ScanReason(code="unsupported_design"),)
    assert family.study_for(plan.scope.focal.entry.identity, candidate.entry.identity) is None
    unsupported = _configured_registry((2, 2, 2, 0))
    assert unsupported.plan_for("A").family_size == 18
    assert unsupported.adjustment_family_size == 54
    with pytest.raises(CodedError) as caught:
        unsupported.plan_for("D")
    assert caught.value.context == {"field": "metrics", "reason": "unsupported_metrics"}


def test_explicit_sets_have_a_separate_210_slot_budget_and_bind_the_request():
    requested = tuple(
        ("A", *others)
        for width in (2, 3, 4)
        for others in combinations(("B", "C", "D", "E"), width)
    )
    plain = _configured_registry((2, 2, 2, 2, 2))
    family = _configured_registry((2, 2, 2, 2, 2), requested=requested)
    plan = family.plan_for("A")
    assert plan.adjustment_size == 120 and plan.combination_family_size == 210
    assert len(plan.combinations) == 11
    assert family.adjustment_family_id == plain.adjustment_family_id
    assert family.combination_family_id != plain.combination_family_id
    assert plan.plan_id != plain.plan_for("A").plan_id
    assert family.plan_for("B").combination_family_size == 210
    four = next(item for item in family.set_studies if len(item.declaration.candidates) == 3)
    assert four.study is not None
    assert len(four.study.factors) == len(four.study.law.archive_sha256) == 4
    assert four.study.entry_open == datetime(2026, 1, 7, tzinfo=UTC)
    assert tuple(factor.experiment for factor in four.study.factors) == ("A", "B", "C", "D")
    assert not {"a", "b", "claims", "registered_at", "alpha"} & four.study.model_dump().keys()
    unavailable = four.model_copy(
        update={
            "study": None,
            "reasons": (ScanReason(code="enrollment_timing_unavailable"),),
        }
    )
    changed = family.model_copy(
        update={
            "set_studies": tuple(
                unavailable if item == four else item for item in family.set_studies
            ),
        }
    )
    assert changed.combination_family_size == 210
    assert changed.adjustment_family_id == family.adjustment_family_id
    assert changed.combination_family_id != family.combination_family_id


def test_staggered_admission_uses_exact_pair_scope_not_the_outer_population_or_bound():
    def capture_one(plan, candidate, study):
        evidence = _assignment_evidence(study, plan.scope.cutoff)
        pairs = tuple(
            PairInput(
                candidate=item,
                value=CapturedAssignmentPair(
                    evidence=evidence,
                    focal_side="A"
                    if study.a.experiment == plan.scope.focal.entry.identity.experiment_id
                    else "B",
                )
                if item == candidate
                else UnavailablePair(reasons=(ScanReason(code="pair_evidence_missing"),)),
            )
            for item in plan.candidates
        )
        return ScanCapture(
            plan=plan,
            observed_inventory=observed_inventory(plan.inventory, cutoff=plan.scope.cutoff),
            coverage="complete",
            pairs=pairs,
        )

    family = _configured_registry()
    expected_days = {
        ("A", "B"): 3,
        ("A", "C"): 5,
        ("A", "D"): 7,
        ("B", "A"): 3,
        ("B", "C"): 5,
        ("B", "D"): 7,
        ("C", "A"): 5,
        ("C", "B"): 5,
        ("C", "D"): 7,
        ("D", "A"): 7,
        ("D", "B"): 7,
        ("D", "C"): 7,
    }
    for name, outer_day in (("A", 3), ("B", 3), ("C", 5), ("D", 7)):
        plan = family.plan_for(name)
        assert plan.scope.entry_open.day == outer_day
        assert all(not candidate.reasons for candidate in plan.candidates)
        for candidate in plan.candidates:
            assert isinstance(candidate, ScanCandidate)
            study = family.study_for(plan.scope.focal.entry.identity, candidate.entry.identity)
            assert study is not None
            assert (
                study.entry_open.day
                == expected_days[(name, candidate.entry.identity.experiment_id)]
            )
            captured = capture_one(plan, candidate, study)
            retained = next(pair for pair in captured.pairs if pair.candidate == candidate)
            assert retained.value.evidence.study.entry_open == study.entry_open
    plan = family.plan_for("A")
    candidate = plan.candidates[-1]
    assert isinstance(candidate, ScanCandidate)
    study = family.study_for(plan.scope.focal.entry.identity, candidate.entry.identity)
    assert study is not None and study.entry_open != plan.scope.entry_open
    wrong_population = study.model_copy(update={"population_id": plan.scope.focal.population_id})
    wrong_entry = study.model_copy(update={"entry_open": plan.scope.entry_open})
    for invalid, reason in (
        (wrong_population, "population_mismatch"),
        (wrong_entry, "incompatible_window"),
    ):
        with pytest.raises(CodedError) as caught:
            capture_one(plan, candidate, invalid)
        assert caught.value.context == {"field": "pairs", "reason": reason}


def test_complete_configured_coverage_needs_the_exact_observed_registry_not_a_historic_freeze():
    plan = _configured_registry().plan_for("A")
    assert plan.inventory.frozen_at is None and plan.roster_coverage == "complete"
    observed = observed_inventory(plan.inventory, cutoff=plan.scope.cutoff)
    capture = ScanCapture(
        plan=plan,
        observed_inventory=observed,
        coverage="complete",
        pairs=_unavailable_pairs(plan),
    )
    assert capture.coverage == "complete"
    missing_focal = observed.model_copy(
        update={
            "entries": tuple(
                entry
                for entry in observed.entries
                if entry.identity != plan.scope.focal.entry.identity
            ),
        }
    )
    extra = observed.model_copy(
        update={"entries": (*observed.entries, inventory_entry("unexpected"))}
    )
    for changed in (None, missing_focal, extra):
        with pytest.raises(CodedError) as caught:
            ScanCapture(
                plan=plan,
                observed_inventory=changed,
                coverage="complete",
                pairs=_unavailable_pairs(plan),
            )
        assert caught.value.context == {"field": "coverage", "reason": "unproved_complete"}
        partial = ScanCapture(
            plan=plan,
            observed_inventory=changed,
            coverage="partial",
            pairs=_unavailable_pairs(plan),
        )
        assert partial.plan.adjustment_size == 72


def test_history_coverage_is_not_admission_and_unknown_upper_coverage_stays_partial():
    family = _configured_registry()
    plan = family.plan_for("A")
    assert family.covered_from == datetime(2025, 10, 1, tzinfo=UTC)
    assert plan.scope.entry_open == datetime(2026, 1, 3, tzinfo=UTC)
    unknown = family.model_copy(update={"complete_through": None}).plan_for("A")
    assert unknown.roster_coverage == "partial"
    observed = observed_inventory(plan.inventory, cutoff=plan.scope.cutoff)
    with pytest.raises(CodedError) as caught:
        ScanCapture(
            plan=unknown,
            observed_inventory=observed,
            coverage="complete",
            pairs=_unavailable_pairs(unknown),
        )
    assert caught.value.context == {"field": "coverage", "reason": "unproved_complete"}


def test_assignment_pair_json_roundtrip_and_capture_id_bind_actual_bounded_evidence():
    family = _configured_registry()
    references = tuple(item.ref for item in family.experiments)
    members = family.family_members
    identities = (family.adjustment_family_id, family.combination_family_id)
    plan = family.plan_for("A")
    assert plan.configured_family is not None
    assert plan.configured_family.family_members == members
    assert tuple(item.ref for item in plan.configured_family.experiments) == references
    assert (
        plan.configured_family.adjustment_family_id,
        plan.configured_family.combination_family_id,
    ) == identities
    plan_identity = plan.plan_id
    adjustment_identity = plan.adjustment_family_id
    local_members = plan.family_members
    focal = plan.scope.focal.entry.identity
    pairs = []
    for candidate in plan.candidates:
        assert isinstance(candidate, ScanCandidate)
        study = family.study_for(focal, candidate.entry.identity)
        assert study is not None
        pairs.append(
            PairInput(
                candidate=candidate,
                value=CapturedAssignmentPair(
                    evidence=_assignment_evidence(study, plan.scope.cutoff),
                    focal_side="A",
                ),
            )
        )
    capture = ScanCapture(
        plan=plan,
        observed_inventory=observed_inventory(plan.inventory, cutoff=plan.scope.cutoff),
        coverage="complete",
        pairs=tuple(pairs),
    )
    wire = capture.model_dump_json()
    restored = ScanCapture.model_validate_json(wire)
    assert restored == capture
    assert restored.capture_id == capture.capture_id
    assert restored.plan.adjustment_size == 72
    assert restored.plan.plan_id == plan_identity
    assert restored.plan.adjustment_family_id == adjustment_identity
    assert restored.plan.family_members == local_members
    assert restored.plan.configured_family is not None
    assert (
        restored.plan.configured_family.adjustment_family_id,
        restored.plan.configured_family.combination_family_id,
    ) == identities
    assert all(isinstance(pair.value, CapturedAssignmentPair) for pair in restored.pairs)
    value = capture.pairs[0].value
    assert isinstance(value, CapturedAssignmentPair)
    reference = AssignmentEvidenceRef(
        study_id=value.evidence.study.study_id,
        generation_id=value.evidence.capture.generation_id,
        study_sha256=value.evidence.study.study_sha256,
        evidence_sha256=value.evidence.evidence_sha256,
    )
    detail = PairDetail(
        candidate=capture.pairs[0].candidate,
        status="captured",
        reasons=(),
        focal_side=value.focal_side,
        evidence=reference,
        eligibility_counts=value.evidence.eligibility_counts,
        gate_counts=value.evidence.gate_counts,
        delivery_counts=value.evidence.delivery_counts,
        cells=value.evidence.cells,
    )
    restored_detail = PairDetail.model_validate_json(detail.model_dump_json())
    assert isinstance(restored_detail.evidence, AssignmentEvidenceRef)
    assert restored_detail.evidence.study_sha256 == value.evidence.study.study_sha256
    assert restored_detail.evidence.evidence_sha256 == value.evidence.evidence_sha256
    assert not {"plan_sha256", "family_sha256"} & reference.model_dump().keys()
    changed_evidence = value.evidence.model_copy(
        update={
            "capture": value.evidence.capture.model_copy(
                update={"generation_id": "another-source-generation"}
            ),
        }
    )
    changed = capture.model_copy(
        update={
            "pairs": (
                capture.pairs[0].model_copy(
                    update={"value": value.model_copy(update={"evidence": changed_evidence})}
                ),
                *capture.pairs[1:],
            ),
        }
    )
    assert changed_evidence.evidence_sha256 != value.evidence.evidence_sha256
    assert changed.capture_id != capture.capture_id


def test_assignment_capture_rejects_a_different_cutoff_and_invented_metric_issues():
    family = _configured_registry()
    plan = family.plan_for("A")
    candidate = plan.candidates[0]
    assert isinstance(candidate, ScanCandidate)
    study = family.study_for(plan.scope.focal.entry.identity, candidate.entry.identity)
    assert study is not None
    evidence = _assignment_evidence(study, plan.scope.cutoff)
    value = CapturedAssignmentPair(evidence=evidence, focal_side="A")
    later = evidence.model_copy(
        update={
            "capture": evidence.capture.model_copy(
                update={"cutoff": plan.scope.cutoff + timedelta(seconds=1)}
            ),
        }
    )
    incorrect = (
        (value.model_copy(update={"evidence": later}), "overlap.scan.cutoff_mismatch"),
        (
            value.model_copy(
                update={
                    "metric_issues": (
                        MetricIssue(metric="save", reasons=(ScanReason(code="metric_missing"),)),
                    )
                }
            ),
            "overlap.scan.invalid",
        ),
    )
    for replacement, code in incorrect:
        with pytest.raises(CodedError) as caught:
            ScanCapture(
                plan=plan,
                observed_inventory=None,
                coverage="not_captured",
                pairs=(
                    PairInput(candidate=candidate, value=replacement),
                    *_unavailable_pairs(plan)[1:],
                ),
            )
        assert caught.value.code == code
    assert caught.value.context == {"field": "metric_issues", "reason": "metric_issue_mismatch"}


def test_configured_family_rejects_missing_directed_slots_and_wrong_pair_entry():
    family = _configured_registry()
    with pytest.raises(CodedError) as dropped:
        family.model_copy(update={"pair_studies": family.pair_studies[1:]})
    assert dropped.value.context == {"field": "pair_studies", "reason": "duplicate_or_missing_pair"}
    first = family.pair_studies[0]
    assert first.study is not None
    wrong = first.model_copy(
        update={
            "entry_open": datetime(2026, 1, 1, tzinfo=UTC),
            "study": first.study.model_copy(
                update={"entry_open": datetime(2026, 1, 1, tzinfo=UTC)}
            ),
        }
    )
    with pytest.raises(CodedError) as substituted:
        family.model_copy(update={"pair_studies": (wrong, *family.pair_studies[1:])})
    assert substituted.value.context == {"field": "pair_studies", "reason": "incompatible_window"}


def test_legacy_scan_json_keeps_new_fields_absent_and_its_original_local_budget(restored_pair):
    plan, _ = restored_pair
    wire = plan.model_dump_json()
    assert "configured_family" not in json.loads(wire)
    assert plan.adjustment_size == plan.family_size == 6
    assert plan.adjustment_family_id == plan.family_id
    assert InteractionScanPlan.model_validate_json(wire).plan_id == plan.plan_id


def test_joint_study_validates_all_factor_draws_and_archive_count_without_launch_claims():
    family = _configured_registry(requested=(("A", "B", "C", "D"),))
    study = family.set_studies[0].study
    assert study is not None
    altered = study.factors[-1].model_copy(update={"arm_draw_id": study.factors[0].arm_draw_id})
    with pytest.raises(CodedError) as shared:
        study.model_copy(update={"factors": (*study.factors[:-1], altered)})
    assert shared.value.context == {"field": "factors", "reason": "shared_arm_draw"}
    with pytest.raises(CodedError) as archives:
        study.model_copy(
            update={
                "law": study.law.model_copy(
                    update={"archive_sha256": study.law.archive_sha256[:-1]}
                ),
            }
        )
    assert archives.value.context == {"field": "law", "reason": "archive_count_mismatch"}
    assert (
        ConfiguredJointStudy.model_validate_json(study.model_dump_json()).study_sha256
        == study.study_sha256
    )
    changed = study.model_copy(update={"population_id": "different-joint-population"})
    assert changed.study_sha256 != study.study_sha256


def test_missing_archive_retains_visible_declaration_slots_without_a_fictional_revision():
    family = _configured_registry(missing_archive="D", requested=(("A", "B", "C", "D"),))
    missing = family.experiment_for("D")
    assert missing.assignment is None and missing.archive_entry is None
    assert family.adjustment_family_size == 72
    assert len(family.family_members) == 72
    assert all(isinstance(member.pair, ConfiguredPairKey) for member in family.family_members)
    plan = family.plan_for("A")
    assert plan.family_size == 18 and plan.adjustment_size == 72
    candidate = plan.candidates[-1]
    assert isinstance(candidate, UnresolvedScanCandidate)
    assert candidate.key.candidate == missing.ref
    assert candidate.reasons == (ScanReason(code="archive_missing"),)
    assert not {"target", "revision", "entry", "entry_open"} & candidate.model_dump().keys()
    assert plan.roster_coverage == "partial"
    requested = family.set_studies[0]
    assert requested.study is None and requested.entry_open is None
    assert isinstance(requested.declaration, ConfiguredSetKey)
    assert len(requested.declaration.assignments) == 16
    assert plan.combination_family_size == 22
    assert plan.combinations == (requested.declaration,)
    observed = observed_inventory(plan.inventory, cutoff=plan.scope.cutoff)
    capture = ScanCapture(
        plan=plan,
        observed_inventory=observed,
        coverage="partial",
        pairs=tuple(
            PairInput(
                candidate=item,
                value=UnavailablePair(
                    reasons=item.reasons or (ScanReason(code="pair_evidence_missing"),)
                ),
            )
            for item in plan.candidates
        ),
    )
    assert (
        ScanCapture.model_validate_json(capture.model_dump_json()).capture_id == capture.capture_id
    )
    scan = InteractionScan(
        plan=plan,
        capture_id=capture.capture_id,
        observed_inventory=observed,
        coverage="partial",
        rows=tuple(
            ScanRow(
                key=member,
                estimate=None,
                se=None,
                df=None,
                lower=None,
                upper=None,
                availability="unavailable",
                reasons=(ScanReason(code="archive_missing"),),
                cells=(),
                evidence_sha256=None,
                decision=None,
            )
            for member in plan.family_members
        ),
        details=tuple(
            PairDetail(
                candidate=item,
                status="unavailable",
                reasons=item.reasons,
                focal_side=None,
                evidence=None,
                eligibility_counts=None,
                gate_counts=None,
                delivery_counts=(),
                cells=(),
            )
            for item in plan.candidates
        ),
    )
    restored = InteractionScan.model_validate_json(scan.model_dump_json())
    assert len(restored.rows) == 18
    assert sum(isinstance(row.key.pair, ConfiguredPairKey) for row in restored.rows) == 6
    with pytest.raises(CodedError) as incomplete:
        capture.model_copy(update={"coverage": "complete"})
    assert incomplete.value.context == {"field": "coverage", "reason": "unproved_complete"}
    with pytest.raises(CodedError) as focal:
        family.plan_for("D")
    assert focal.value.context == {"field": "focal", "reason": "assignment_law_unavailable"}


def test_unbounded_member_is_still_an_archived_candidate_for_a_bounded_focal():
    family = _configured_registry(unbounded="D")
    plan = family.plan_for("A")
    assert plan.adjustment_size == 72 and plan.family_size == 18
    candidate = plan.candidates[-1]
    assert isinstance(candidate, ScanCandidate) and not candidate.reasons
    study = family.study_for(plan.scope.focal.entry.identity, candidate.entry.identity)
    assert study is not None
    assert (study.start, study.end) == (plan.scope.start, plan.scope.end)
    assert family.experiment_for("D").end is None
    assert family.experiment_for("D").assignment is not None
    with pytest.raises(CodedError) as focal:
        family.plan_for("D")
    assert focal.value.context == {"field": "focal", "reason": "missing_fixed_horizon"}
    observed = observed_inventory(plan.inventory, cutoff=plan.scope.cutoff)
    capture = ScanCapture(
        plan=plan,
        observed_inventory=observed,
        coverage="complete",
        pairs=_unavailable_pairs(plan),
    )
    assert capture.coverage == "complete"


def test_unresolved_law_preserves_real_namespace_identity_as_local_unavailability():
    family = _configured_registry()
    original = family.experiment_for("D")
    assignment = _assignment(original)
    reason = ScanReason(code="unit_namespace_mismatch")
    changed = original.model_copy(
        update={
            "assignment": None,
            "archive_entry": assignment.entry.model_copy(update={"unit_namespace": "another-unit"}),
            "reasons": (reason,),
        }
    )
    pairs = tuple(
        item.model_copy(
            update={
                "entry_open": None,
                "study": None,
                "reasons": (reason,),
            }
        )
        if "D" in (item.declaration.focal.name, item.declaration.candidate.name)
        else item
        for item in family.pair_studies
    )
    family = family.model_copy(
        update={
            "experiments": tuple(
                changed if item.name == "D" else item for item in family.experiments
            ),
            "pair_studies": pairs,
        }
    )
    plan = family.plan_for("A")
    candidate = plan.candidates[-1]
    assert isinstance(candidate, ScanCandidate)
    assert candidate.entry.identity == assignment.entry.identity
    assert candidate.entry.unit_namespace == "another-unit"
    assert candidate.reasons == (reason,)
    assert plan.adjustment_size == 72 and plan.family_size == 18
    assert family.study_for(plan.scope.focal.entry.identity, candidate.entry.identity) is None


def test_all_late_candidates_keep_exact_pair_bounds_and_use_only_the_real_focal_opening():
    family = _configured_registry()
    late = datetime(2026, 1, 16, tzinfo=UTC)
    experiments = tuple(
        item.model_copy(
            update={
                "assignment": _assignment(item).model_copy(update={"admission_open": late}),
            }
        )
        if item.name != "A"
        else item
        for item in family.experiments
    )
    reason = ScanReason(code="incompatible_window")
    pairs = tuple(
        item.model_copy(update={"entry_open": late, "study": None, "reasons": (reason,)})
        for item in family.pair_studies
    )
    changed = family.model_copy(update={"experiments": experiments, "pair_studies": pairs})
    plan = changed.plan_for("A")
    assert plan.scope.entry_open == _assignment(changed.experiment_for("A")).admission_open
    assert plan.scope.entry_open == datetime(2026, 1, 1, tzinfo=UTC)
    assert {item.entry_open for item in changed.pair_studies} == {late}
    assert all(item.study is None for item in changed.pair_studies)
    assert all(candidate.reasons == (reason,) for candidate in plan.candidates)
    assert plan.family_size == 18 and plan.adjustment_size == 72
    assert plan.inventory.frozen_at is None
    with pytest.raises(CodedError) as focal:
        changed.plan_for("B")
    assert focal.value.context == {"field": "focal", "reason": "incompatible_window"}
