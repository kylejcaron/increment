"""Fixed scan families against independent cell-mean and Welch calculations."""

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from scipy.stats import t

from increment._overlap_evidence import (
    OverlapMomentCell,
    OverlapResidualSum,
    _LegacyOverlapCell,
)
from increment.errors import CodedError
from increment.estimation import interaction_scan as scan_estimation
from increment.estimation.interaction_scan import evaluate_interaction_scan
from increment.estimation.overlap import analyze_overlap
from increment.semantics.interaction_scan import (
    CapturedPair,
    ExperimentIdentity,
    FactorId,
    FocalStudy,
    InteractionInventory,
    InventoryEntry,
    MetricIssue,
    ObservedInventory,
    PairEvidenceRef,
    PairInput,
    ScanCandidate,
    ScanCapture,
    ScanReason,
    ScanRow,
    UnavailablePair,
    freeze_interaction_scan,
)
from increment.semantics.overlap import (
    CellId,
    OverlapClaim,
    OverlapEvidence,
    OverlapFactor,
)

_CELL_IDS: tuple[CellId, ...] = ("00", "10", "01", "11")
_RATES = (0.31, 0.34, 0.30, 0.28)
_A = ("a_given_b_off", "a_given_b_on", "interaction")
_B = ("b_given_a_off", "b_given_a_on", "interaction")


@pytest.fixture(scope="module")
def saved_pair():
    path = Path(__file__).parents[1] / "fixtures" / "overlap" / "contract_v1.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return OverlapEvidence.from_json(
        raw["wire"], expected_sha256=raw["evidence"]["evidence_sha256"]
    )


def _bernoulli_moments(n: int, successes: int) -> tuple[float | None, float | None, float | None]:
    """Derive fixture moments for a complete binary cell without production helpers."""
    if n == 0:
        return None, None, None
    if successes == n:
        return 1.0, 0.0, 0.0
    return 0.0, successes / n, successes * (n - successes) / n


def _binary_cells(counts, successes):
    return tuple(
        _LegacyOverlapCell(
            metric="orders",
            cell=cell,
            n_assigned=n,
            n_observed=n,
            n_missing=0,
            n_pending=0,
            n_success=k,
            anchor=anchor,
            mean_delta=delta,
            m2=m2,
        )
        for cell, n, k in zip(_CELL_IDS, counts, successes, strict=True)
        for anchor, delta, m2 in (_bernoulli_moments(n, k),)
    )


def _mean_cells(anchors, deltas, sums_sq):
    return tuple(
        _LegacyOverlapCell(
            metric="orders",
            cell=cell,
            n_assigned=40,
            n_observed=40,
            n_missing=0,
            n_pending=0,
            n_success=None,
            anchor=anchor,
            mean_delta=delta,
            m2=m2,
        )
        for cell, anchor, delta, m2 in zip(_CELL_IDS, anchors, deltas, sums_sq, strict=True)
    )


def _evidence(saved, cells, *, format=1, focal_side: FactorId = "A", alpha=0.05, conflict=False):
    plan = saved.plan.model_copy(
        update={
            "metrics": (
                saved.plan.metrics[0].model_copy(
                    update={"kind": "mean" if cells[0].n_success is None else "binary_mean"}
                ),
            ),
            "claims": tuple(
                OverlapClaim(metric="orders", contrast=contrast, alternative="difference")
                for contrast in (_A if focal_side == "A" else _B)
            ),
            "alpha": alpha,
        }
    )
    target = sum(cell.n_assigned for cell in cells)
    deliveries = tuple(
        delivery.model_copy(
            update={
                "n_without_delivery": cell.n_assigned - inconsistent,
                "n_matching": 0,
                "n_inconsistent": inconsistent,
            }
        )
        for pos, delivery in enumerate(saved.delivery_counts[:8])
        for cell in (cells[pos // 2],)
        for inconsistent in (int(conflict and pos == 0),)
    )
    return saved.model_copy(
        update={
            "format": format,
            "plan": plan,
            "eligibility_counts": (0, 0, 0, target),
            "gate_counts": (target, *(0,) * 24),
            "delivery_counts": deliveries + saved.delivery_counts[8:],
            "cells": cells,
        }
    )


def _capture(
    evidence,
    *,
    focal_side: FactorId = "A",
    candidates=1,
    other_metric=False,
    partial=False,
    candidate_reasons: tuple[str, ...] = (),
):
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

    a = entry(pair.a, pair.law.archive_sha256[0])
    b = entry(pair.b, pair.law.archive_sha256[1])
    focal, other = (a, b) if focal_side == "A" else (b, a)
    if candidate_reasons:
        other = other.model_copy(update={"reasons": candidate_reasons})
    extras = tuple(
        other.model_copy(
            update={
                "identity": ExperimentIdentity(
                    target=f"extra-target-{i}", experiment_id=f"extra-experiment-{i}", revision="r1"
                )
            }
        )
        for i in range(candidates - 1)
    )
    source = {
        "universe_id": "warehouse-tests",
        "source_id": "inventory",
        "version": "version-1",
        "digest": "a" * 64,
        "covered_from": pair.entry_open,
        "complete_through": pair.end,
        "entries": (focal, other, *extras),
    }
    metrics = pair.metrics
    issues = ()
    if other_metric:
        metrics += (
            pair.metrics[0].model_copy(update={"name": "other", "definition_sha256": "b" * 64}),
        )
        issues = (MetricIssue(metric="other", reasons=(ScanReason(code="metric_missing"),)),)
    cutoff = evidence.capture.cutoff
    plan = freeze_interaction_scan(
        inventory=InteractionInventory(**source, coverage="complete", frozen_at=pair.registered_at),
        focal=FocalStudy(
            entry=focal,
            population_id=pair.population_id,
            eligibility_rule_sha256=pair.eligibility_rule_sha256,
            enrollment_rule_sha256=pair.enrollment_rule_sha256,
            target=pair.target,
        ),
        metrics=metrics,
        entry_open=pair.entry_open,
        start=pair.start,
        end=pair.end,
        cutoff=cutoff,
        alpha=pair.alpha,
    )
    return ScanCapture(
        plan=plan,
        coverage="partial" if partial else "complete",
        observed_inventory=ObservedInventory.model_validate(
            {**source, "cutoff": cutoff, "coverage": "partial" if partial else "complete"}
        ),
        pairs=tuple(
            PairInput(
                candidate=candidate,
                value=(
                    CapturedPair(evidence=evidence, focal_side=focal_side, metric_issues=issues)
                    if isinstance(candidate, ScanCandidate) and candidate.entry == other
                    else UnavailablePair(reasons=(ScanReason(code="pair_evidence_missing"),))
                ),
            )
            for candidate in plan.candidates
        ),
    )


def _restored(evidence):
    return OverlapEvidence.from_json(evidence.to_json(), expected_sha256=evidence.evidence_sha256)


def _captured_rows(scan):
    return tuple(row for row in scan.rows if row.key.metric == "orders" and row.evidence_sha256)


def _oracle(counts, rates, c, *, members):
    estimate = sum(weight * rate for weight, rate in zip(c, rates, strict=True))
    terms = tuple(
        (weight**2 * rate * (1 - rate) / (n - 1), n - 1)
        for weight, rate, n in zip(c, rates, counts, strict=True)
        if weight
    )
    variance = sum(value for value, _ in terms)
    df = variance**2 / sum(value**2 / dof for value, dof in terms)
    se = math.sqrt(variance)
    half_width = float(t.isf(0.05 / (2 * members), df)) * se
    return estimate, se, df, estimate - half_width, estimate + half_width


@pytest.mark.parametrize(
    ("extra_metric", "members", "expected_bounds"),
    [
        (
            False,
            9,
            ((0.01163917, 0.04836083), (-0.03779279, -0.00220721), (-0.07556624, -0.02443376)),
        ),
        (
            True,
            18,
            (
                (0.010192767, 0.049807233),
                (-0.039194453, -0.000805547),
                (-0.077580046, -0.022419954),
            ),
        ),
    ],
)
def test_frozen_family_includes_unavailable_candidates_and_metrics(
    saved_pair, extra_metric, members, expected_bounds
):
    evidence = _evidence(saved_pair, _binary_cells((10_000,) * 4, (3100, 3400, 3000, 2800)))
    capture = _capture(evidence, candidates=3, other_metric=extra_metric)
    scan = evaluate_interaction_scan(capture)

    assert len(scan.rows) == members
    assert tuple(row.key for row in scan.rows) == capture.plan.family_members
    rows = _captured_rows(scan)
    assert tuple(row.estimate for row in rows) == pytest.approx((0.03, -0.02, -0.05))
    for row, bounds in zip(rows, expected_bounds, strict=True):
        assert (row.lower, row.upper) == pytest.approx(bounds, abs=1e-7)
        assert row.decision == "detected"
    for row in scan.rows:
        if row not in rows:
            assert (row.availability, row.estimate, row.lower, row.upper, row.decision) == (
                "unavailable",
                None,
                None,
                None,
                None,
            )
            assert row.reasons[0].code == (
                "metric_missing" if row.evidence_sha256 else "pair_evidence_missing"
            )


def _saved_relative_rows(scan):
    return tuple(
        ScanRow.model_validate(row)
        for row in scan.model_dump(mode="json").get("relative_rows", ())
        if row["key"]["metric"] == "orders"
    )


@pytest.mark.parametrize("side", ["A", "B"])
def test_relative_bounds_account_for_each_baseline_and_the_full_family(saved_pair, side):
    counts = (10_000,) * 4
    evidence = _evidence(
        saved_pair, _binary_cells(counts, (3100, 3400, 3000, 2800)), focal_side=side
    )
    scan = evaluate_interaction_scan(
        _capture(evidence, focal_side=side, candidates=3, other_metric=True)
    )
    off, on, difference = (row for row in _saved_relative_rows(scan) if row.evidence_sha256)
    pairs = ((0.31, 0.34), (0.30, 0.28)) if side == "A" else ((0.31, 0.30), (0.34, 0.28))
    critical = t.isf(0.05 / 36, 9999)
    estimates = []
    intervals = []
    for row, (control, treated) in zip((off, on), pairs, strict=True):
        assert row.estimate == pytest.approx(treated / control - 1)
        assert row.lower is not None and row.estimate is not None and row.upper is not None
        assert row.lower < row.estimate < row.upper
        for lift in (row.lower, row.upper):
            ratio = 1 + lift
            se = math.sqrt((treated * (1 - treated) + ratio**2 * control * (1 - control)) / 9999)
            assert abs((treated - ratio * control) / se) == pytest.approx(critical)
        estimates.append(row.estimate)
        intervals.append((row.lower, row.upper))
    assert difference.estimate == pytest.approx(estimates[1] - estimates[0])
    (off_lower, off_upper), (on_lower, on_upper) = intervals
    assert (difference.lower, difference.upper) == pytest.approx(
        (on_lower - off_upper, on_upper - off_lower)
    )


def test_weak_relative_baseline_does_not_erase_the_other_comparison(saved_pair):
    cells = _mean_cells((-0.99, -0.60, 1.0, 2.0), (1.0,) * 4, (40.0,) * 4)
    scan = evaluate_interaction_scan(_capture(_evidence(saved_pair, cells)))
    off, on, difference = _saved_relative_rows(scan)
    assert off.estimate is off.lower is off.upper is None
    assert off.reasons[-1] == ScanReason(code="relative_baseline_uncertain", cell="00")
    assert on.estimate == pytest.approx(0.5)
    assert on.lower is not None and on.estimate is not None and on.upper is not None
    assert on.lower < on.estimate < on.upper
    assert difference.estimate is difference.decision is None
    assert difference.reasons[-1] == off.reasons[-1]
    assert scan.rows[0].estimate == pytest.approx(0.39)


def test_relative_interaction_retains_the_difference_of_large_lifts(saved_pair):
    cells = _mean_cells((0.0, 1e16, 0.0, 1e16), (1.0, 1.0, 1.0, 2.0), (40.0,) * 4)
    scan = evaluate_interaction_scan(_capture(_evidence(saved_pair, cells)))
    _, _, difference = _saved_relative_rows(scan)
    assert difference.estimate == pytest.approx(1.0)


def test_exact_relative_means_survive_pair_detail_serialization_and_replay(saved_pair):
    cells = tuple(
        OverlapMomentCell(
            metric="orders",
            cell=cell,
            n_assigned=40,
            n_observed=40,
            n_missing=0,
            n_pending=0,
            n_success=None,
            anchor=anchor,
            residual_sum=OverlapResidualSum(coefficient="5", exponent=3),
            m2=40.0,
        )
        for cell, anchor in zip(_CELL_IDS, (1e16, 1e16 + 2, 1e16, 1e16 + 6), strict=True)
    )
    evidence = _evidence(saved_pair, cells, format=2)
    baseline = Fraction(10**16 + 1)
    for receipt in (evidence, _restored(evidence)):
        scan = evaluate_interaction_scan(_capture(receipt))
        assert tuple(row.estimate for row in scan.rows) == (2.0, 6.0, 4.0)
        relative = _saved_relative_rows(scan)
        assert tuple(row.estimate for row in relative) == tuple(
            float(Fraction(numerator) / baseline) for numerator in (2, 6, 4)
        )
        serialized = scan.model_dump(mode="json")["details"][0]["cells"]
        assert tuple(cell["cell"] for cell in serialized) == _CELL_IDS
        assert all(
            cell["residual_sum"] == {"coefficient": "5", "exponent": 3} for cell in serialized
        )


def test_missing_both_on_cell_after_replay_keeps_off_and_full_family(saved_pair):
    evidence = _evidence(
        saved_pair, _binary_cells((10_000, 10_000, 10_000, 0), (3100, 3400, 3000, 0))
    )
    scan = evaluate_interaction_scan(_capture(_restored(evidence), candidates=3))
    off, on, direct = _captured_rows(scan)

    assert len(scan.rows) == 9
    assert (off.lower, off.upper) == pytest.approx((0.01163917, 0.04836083), abs=1e-7)
    for row in (on, direct):
        assert row.availability == "unavailable"
        assert row.estimate is row.lower is row.decision is None
        assert row.reasons == (ScanReason(code="empty_cell", cell="11"),)


@pytest.mark.parametrize(
    ("side", "contrasts", "weights", "detected"),
    [
        ("A", _A, ((-1, 1, 0, 0), (0, 0, -1, 1), (1, -1, -1, 1)), (True, True, True)),
        ("B", _B, ((-1, 0, 1, 0), (0, -1, 0, 1), (1, -1, -1, 1)), (False, True, True)),
    ],
)
def test_focal_orientation_matches_fixed_family_before_and_after_replay(
    saved_pair, side, contrasts, weights, detected
):
    counts = (18_000, 12_000, 10_000, 8000)
    cells = _binary_cells(counts, (5580, 4080, 3000, 2240))
    evidence = _evidence(saved_pair, cells, focal_side=side)
    for receipt in (evidence, _restored(evidence)):
        scan = evaluate_interaction_scan(_capture(receipt, focal_side=side))
        pair_rows = {row.contrast: row for row in analyze_overlap(receipt).rows}
        assert len(scan.rows) == 3
        for row, key, c, yes in zip(scan.rows, contrasts, weights, detected, strict=True):
            estimate, se, df, lower, upper = _oracle(counts, _RATES, c, members=3)
            assert row.estimate == pytest.approx(estimate, abs=1e-12)
            assert row.se == pytest.approx(se, abs=1e-7)
            assert row.df == pytest.approx(df, abs=0.001)
            assert (row.lower, row.upper) == pytest.approx((lower, upper), abs=1e-7)
            assert row.decision == ("detected" if yes else "none_detected")
            fit = pair_rows[key]
            assert (row.estimate, row.se, row.df, row.lower, row.upper) == (
                fit.estimate,
                fit.se,
                fit.df,
                fit.lower,
                fit.upper,
            )
            assert tuple(cell.cell for cell in row.cells) == tuple(
                cell for cell, weight in zip(_CELL_IDS, c, strict=True) if weight
            )

    absent = _binary_cells((counts[0], 0, *counts[2:]), (5580, 0, 3000, 2240))
    replay = _restored(_evidence(saved_pair, absent, focal_side=side))
    rows = evaluate_interaction_scan(_capture(replay, focal_side=side)).rows
    for row, c in zip(rows, weights, strict=True):
        if c[1]:
            assert row.availability == "unavailable"
            assert row.reasons == (ScanReason(code="empty_cell", cell="10"),)
        else:
            assert row.availability == "decided"
            assert (row.lower, row.upper) == pytest.approx(
                _oracle(counts, _RATES, c, members=3)[3:]
            )


def test_incomplete_roster_leaves_only_descriptive_fit(saved_pair):
    evidence = _evidence(saved_pair, _binary_cells((10_000,) * 4, (3100, 3400, 3000, 2800)))
    scan = evaluate_interaction_scan(_capture(evidence, partial=True))
    off, _, _ = scan.rows

    assert off.availability == "descriptive"
    assert off.estimate == pytest.approx(0.03)
    assert off.se == pytest.approx(_oracle((10_000,) * 4, _RATES, (-1, 1, 0, 0), members=3)[1])
    assert all(row.lower is row.upper is row.decision is None for row in scan.rows)


def test_small_and_sparse_support_keep_intervals_without_decision(saved_pair):
    counts = (29, 100, 100, 100)
    successes = (5, 90, 90, 95)
    evidence = _evidence(saved_pair, _binary_cells(counts, successes))
    off, on, _ = evaluate_interaction_scan(_capture(evidence)).rows

    assert off.availability == on.availability == "fitted_small"
    assert off.decision is on.decision is None
    assert off.lower is not None and off.lower > 0
    rates = tuple(k / n for k, n in zip(successes, counts, strict=True))
    assert (off.lower, off.upper) == pytest.approx(
        _oracle(counts, rates, (-1, 1, 0, 0), members=3)[3:]
    )
    assert off.reasons == (
        ScanReason(code="small_cell", cell="00"),
        ScanReason(code="sparse_binary_events", cell="00"),
    )
    assert on.reasons == (ScanReason(code="sparse_binary_events", cell="11"),)


def test_missing_pending_singleton_and_zero_variance_have_distinct_reasons(saved_pair):
    cells = _binary_cells((1, 40, 40, 40), (0, 0, 12, 12))
    cells = (
        *cells[:2],
        cells[2].model_copy(
            update={
                "n_observed": 38,
                "n_pending": 1,
                "n_missing": 1,
                "anchor": None,
                "mean_delta": None,
                "m2": None,
            }
        ),
        cells[3],
    )
    evidence = _evidence(saved_pair, cells)
    off, on, _ = evaluate_interaction_scan(_capture(evidence)).rows

    assert off.availability == "point_only"
    assert off.estimate == 0.0
    assert off.se is off.df is off.lower is off.upper is off.decision is None
    assert off.reasons == (
        ScanReason(code="singleton_cell", cell="00"),
        ScanReason(code="zero_cell_variance", cell="10"),
    )
    assert on.availability == "unavailable"
    assert on.estimate is on.lower is on.decision is None
    assert on.reasons == (
        ScanReason(code="pending_outcomes", cell="01"),
        ScanReason(code="missing_outcomes", cell="01"),
    )


def test_numeric_range_is_row_local_and_delivery_is_a_pair_diagnostic(saved_pair):
    limit = sys.float_info.max
    cells = _mean_cells((-limit, limit, 2.0, 8.0), (1.0,) * 4, (40.0,) * 4)
    evidence = _evidence(saved_pair, cells, conflict=True)
    scan = evaluate_interaction_scan(_capture(evidence))
    off, on, direct = scan.rows
    (detail,) = scan.details

    assert off.availability == direct.availability == "unavailable"
    assert off.estimate is direct.estimate is None
    assert off.reasons == direct.reasons == (ScanReason(code="overlap.numeric.range"),)
    assert on.reasons == ()
    assert on.estimate == 6.0 and on.decision == "detected"
    assert detail.delivery_counts == evidence.delivery_counts
    assert detail.reasons == (ScanReason(code="delivery_conflicts"),)
    assert isinstance(detail.evidence, PairEvidenceRef)
    assert detail.evidence.family_sha256 == evidence.plan.family_sha256
    assert detail.evidence.evidence_sha256 == evidence.evidence_sha256
    assert scan.capture_id == _capture(evidence).capture_id


def test_interval_touching_zero_in_either_direction_is_not_detected(saved_pair):
    # Each conditional has df=78 and SE=1 to working precision. This family
    # level gives an upper-tail t critical value of 1 to working precision.
    cells = _mean_cells((0.0, 1.0, 1.0, 0.0), (1.0,) * 4, (780.0,) * 4)
    evidence = _evidence(saved_pair, cells, alpha=0.961208197662346)
    off, on, _ = evaluate_interaction_scan(_capture(evidence)).rows

    assert (off.lower, off.upper) == (0.0, 2.0)
    assert (on.lower, on.upper) == (-2.0, 0.0)
    assert off.decision == on.decision == "none_detected"


def test_unrepresentable_tail_keeps_descriptive_fit_without_interval(saved_pair):
    cells = _binary_cells((10_000,) * 4, (3100, 3400, 3000, 2800))
    evidence = _evidence(saved_pair, cells, alpha=math.ulp(0.0))
    off, _, _ = evaluate_interaction_scan(_capture(evidence)).rows

    assert off.estimate == pytest.approx(0.03)
    assert off.se == pytest.approx(0.006620754, abs=1e-7)
    assert off.availability == "descriptive"
    assert off.lower is off.upper is off.decision is None
    assert off.reasons == (ScanReason(code="estimation.tails.unresolvable"),)


def test_excluded_candidate_retains_evidence_but_never_fits(saved_pair):
    cells = _binary_cells((10_000,) * 4, (3100, 3400, 3000, 2800))
    evidence = _evidence(saved_pair, cells)
    capture = _capture(evidence, candidate_reasons=("allocation_switch",))

    scan = evaluate_interaction_scan(capture)

    assert tuple(row.key for row in scan.rows) == capture.plan.family_members
    for row in scan.rows:
        assert row.availability == "unavailable"
        assert row.estimate is row.se is row.df is row.lower is row.upper is row.decision is None
        assert row.reasons == (ScanReason(code="allocation_switch"),)
        assert row.evidence_sha256 == evidence.evidence_sha256
    (detail,) = scan.details
    assert detail.evidence is not None
    assert detail.evidence.evidence_sha256 == evidence.evidence_sha256


def test_unavailable_pair_keeps_its_metadata_exclusion_on_every_result_row(saved_pair):
    original = _capture(saved_pair, candidate_reasons=("allocation_switch",))
    (pair,) = original.pairs
    capture = ScanCapture(
        plan=original.plan,
        observed_inventory=original.observed_inventory,
        coverage=original.coverage,
        pairs=(
            PairInput(
                candidate=pair.candidate,
                value=UnavailablePair(reasons=(ScanReason(code="pair_evidence_missing"),)),
            ),
        ),
    )
    scan = evaluate_interaction_scan(capture)
    for row in scan.rows:
        assert row.estimate is None
        assert {reason.code for reason in row.reasons} == {
            "allocation_switch",
            "pair_evidence_missing",
        }


def _registered_joint_family(saved_pair):
    from increment.semantics import interaction_scan as contract

    capture = _capture(saved_pair, candidates=4)
    binary = tuple(metric for metric in capture.plan.metrics if metric.kind == "binary_mean")
    original = capture.plan.model_copy(update={"metrics": binary})
    candidates = tuple(candidate.entry.identity for candidate in original.candidates)
    sets = tuple(
        contract.InteractionCombination(
            candidates=candidates[:count], joint_assignment="independent_unit_bernoulli"
        )
        for count in (2, 3, 4)
    )
    registration = contract.CombinationRegistration(
        registered_at=saved_pair.plan.registered_at,
        scope=original.scope,
        combinations=sets,
        metrics=original.metrics,
    )
    plan = original.model_copy(update={"combination_registration": registration})
    assert plan.plan_id != original.plan_id
    assert capture.observed_inventory is not None
    observed = capture.observed_inventory.model_copy(
        update={"combination_registration_sha256": registration.registration_id}
    )
    reversed_first = sets[0].model_copy(update={"candidates": sets[0].candidates[::-1]})
    reordered = registration.model_copy(update={"combinations": (reversed_first, *sets[1:])})
    assert (
        plan.plan_id != original.model_copy(update={"combination_registration": reordered}).plan_id
    )
    return plan, observed, capture.observed_inventory


def test_joint_combinations_keep_the_registered_family_when_an_arm_is_empty(saved_pair):
    from itertools import product

    from increment.semantics import interaction_scan as contract

    plan, observed, unregistered = _registered_joint_family(saved_pair)
    sets = plan.combinations

    counts_by_size = {3: 20_000, 4: 12_000, 5: 2500}
    rates_by_set = {}
    cells_by_set = {}
    for declared in sets:
        size = len(declared.candidates) + 1
        rates = {}
        cells = []
        for a, b, c, d, e in product((0, 1), repeat=5):
            if (size == 3 and d) or (size < 5 and e):
                continue
            assignment = f"{a}{b}{c}{d}{e}"[:size]
            p = (
                30
                + 4 * a
                + 2 * b
                + c
                + 2 * d
                + e
                + a * b * (1 - 6 * c)
                + a * b * c * d
                + a * b * c * d * e
            ) / 100
            rates[assignment] = p
            n = 0 if assignment == "11111" else counts_by_size[size]
            successes = round(n * p)
            anchor, _delta, m2 = _bernoulli_moments(n, successes)
            residual = successes if successes < n else 0
            shift = (residual & -residual).bit_length() - 1 if residual else 0
            cells.append(
                contract.CombinationCell(
                    metric=plan.metrics[0].name,
                    cell=assignment,
                    n_assigned=n,
                    n_observed=n,
                    n_missing=0,
                    n_pending=0,
                    n_success=successes,
                    anchor=anchor,
                    residual_sum=(
                        OverlapResidualSum(coefficient=str(residual >> shift), exponent=shift)
                        if n
                        else None
                    ),
                    m2=m2,
                )
            )
        rates_by_set[declared] = rates
        cells_by_set[declared] = tuple(cells)

    results = scan_estimation.evaluate_combinations(
        plan, cells_by_set, coverage="complete", observed=observed
    )
    assert [result.family_size for result in results] == [37, 37, 37]
    third, fourth, fifth = results
    assert third.rows[-1].estimate == pytest.approx(-0.06)
    assert [row.estimate for row in fourth.rows[-3:]] == pytest.approx([-0.06, -0.05, 0.01])
    estimates = rates_by_set[sets[1]].values()
    n = counts_by_size[4]
    components = [p * (1 - p) / (n - 1) for p in estimates]
    variance = sum(components)
    df = (n - 1) * variance**2 / sum(v**2 for v in components)
    radius = t.isf(plan.scope.alpha / 74, df) * math.sqrt(variance)
    change = fourth.rows[-1]
    assert (change.lower, change.upper) == pytest.approx((0.01 - radius, 0.01 + radius))
    assert change.decision == "none_detected"
    assert fifth.rows[-3].estimate == pytest.approx(0.01)
    for row in (fifth.rows[-4], fifth.rows[-2], fifth.rows[-1]):
        assert (row.estimate, row.lower, row.upper, row.decision) == (None, None, None, None)
        assert tuple((reason.code, reason.cell) for reason in row.reasons) == (
            ("empty_cell", "11111"),
        )
    del cells_by_set[sets[-1]]
    without_feed = scan_estimation.evaluate_combinations(
        plan, cells_by_set, coverage="complete", observed=observed
    )
    assert without_feed[:2] == results[:2]
    assert without_feed[-1].family_size == 37
    assert without_feed[-1].cells == ()
    assert without_feed[-1].rows[-1].reasons[0].code == "joint_feed_missing"
    not_preregistered = scan_estimation.evaluate_combinations(
        plan, cells_by_set, coverage="complete", observed=unregistered
    )
    contrast = not_preregistered[1].rows[-1]
    assert contrast.estimate == pytest.approx(0.01)
    assert contrast.lower is contrast.upper is contrast.decision is None
    assert contrast.reasons[0].code == "joint_registration_unverified"
    partial = scan_estimation.evaluate_combinations(
        plan,
        cells_by_set,
        coverage="complete",
        observed=observed.model_copy(update={"coverage": "partial"}),
    )
    assert partial[1].rows[-1].lower is None
    assert partial[1].rows[-1].reasons[0].code == "incomplete_inventory"
    cells = cells_by_set[sets[0]]
    cells_by_set[sets[0]] = (cells[0].model_copy(update={"n_success": None}), *cells[1:])
    with pytest.raises(CodedError) as malformed:
        scan_estimation.evaluate_combinations(
            plan, cells_by_set, coverage="complete", observed=observed
        )
    assert malformed.value.context["reason"] == "missing_success_count"
