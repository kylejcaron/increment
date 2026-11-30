"""Fixed scan families against independent cell-mean and Welch calculations."""

import json
import math
import sys
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter
from scipy.special import betainccinv, betaincinv
from scipy.stats import t

from increment.errors import CodedError
from increment.estimation import interaction_scan as scan_estimation
from increment.estimation.interaction_scan import evaluate_interaction_scan
from increment.estimation.overlap import analyze_overlap
from increment.semantics.interaction_history import (
    interaction_definition_sha256,
    interaction_metric_sha256,
)
from increment.semantics.interaction_scan import (
    AssignmentEvidenceRef,
    CapturedAssignmentPair,
    CapturedPair,
    CombinationCell,
    CombinationReason,
    ConfiguredInteractionFamily,
    ConfiguredSetKey,
    ExperimentIdentity,
    FactorId,
    FocalStudy,
    InteractionInventory,
    InteractionScan,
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
from increment.semantics.models import ConversionMetric, MeanMetric
from increment.semantics.overlap import (
    CellId,
    JointAssignmentEvidence,
    OverlapClaim,
    OverlapEvidence,
    OverlapFactor,
    OverlapMetric,
    OverlapMomentCell,
    overlap_digest,
)
from tests.query.test_interaction_history import capture_history
from tests.query.test_interaction_history import shared_source as shared_source
from tests.test_interaction_history_contract import _definitions
from tests.test_interaction_scan_contract import (
    _assignment_evidence,
    _configured_pair,
    _configured_registry,
    _configured_set,
    observed_inventory,
)

_CELL_IDS: tuple[CellId, ...] = ("00", "10", "01", "11")


def _legacy_cell(**payload):
    annotation = OverlapEvidence.model_fields["cells"].annotation
    assert annotation is not None
    return TypeAdapter[Any](annotation).validate_python((payload,))[0]


def _residual_value(**payload):
    annotation = OverlapMomentCell.model_fields["residual_sum"].annotation
    assert annotation is not None
    return TypeAdapter[Any](annotation).validate_python(payload)


def _family(definitions=None, *, rows=None, combinations=(), unavailable=None):
    """Independent semantic inputs; production metadata derivation is tested at the public facade."""
    definitions = definitions or _definitions()
    names = tuple(item.name for item in definitions.experiments)
    by_name = {item.name: item for item in definitions.experiments}
    recipes = {metric.name: metric for metric in definitions.metrics}
    counts = tuple(
        sum(isinstance(recipes[name], (MeanMetric, ConversionMetric)) for name in item.metric_names)
        for item in definitions.experiments
    )
    absent = (
        None
        if rows is None
        else next(
            (name for name in names if name not in {row["experiment_id"] for row in rows}), None
        )
    )
    base = _configured_registry(counts, unavailable=unavailable, missing_archive=absent)
    experiments = []
    for original in base.experiments:
        saved = by_name[original.name]
        metrics = tuple(
            OverlapMetric(
                name=name,
                definition_sha256=interaction_metric_sha256(recipes[name]),
                kind="mean" if isinstance(recipes[name], MeanMetric) else "binary_mean",
                unit="account",
                role="secondary",
                better="lower" if recipes[name].preferred_direction == "decrease" else "higher",
            )
            for name in sorted(saved.metric_names)
            if isinstance(recipes[name], (MeanMetric, ConversionMetric))
        )
        experiments.append(
            original.model_copy(
                update={
                    "definition_sha256": interaction_definition_sha256(saved),
                    "alpha": saved.plan.alpha,
                    "metrics": metrics,
                    "metric_roles": tuple(sorted(saved.plan.role_names().items())),
                }
            )
        )
    experiments = tuple(experiments)
    indexed = {item.name: item for item in experiments}
    return ConfiguredInteractionFamily(
        source_id=base.source_id,
        universe_id=base.universe_id,
        unit_namespace=base.unit_namespace,
        definitions_sha256=base.definitions_sha256,
        mapping_sha256=base.mapping_sha256,
        cutoff=base.cutoff,
        covered_from=base.covered_from,
        complete_through=base.complete_through,
        experiments=experiments,
        pair_studies=tuple(
            _configured_pair(focal, other)
            for focal in experiments
            for other in experiments
            if focal != other
        ),
        set_studies=tuple(
            _configured_set(tuple(indexed[name] for name in requested))
            for requested in combinations
        ),
    )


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
        _legacy_cell(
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
        _legacy_cell(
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
            residual_sum=_residual_value(coefficient="5", exponent=3),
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


def test_intervals_containing_zero_in_either_direction_are_not_detected(saved_pair):
    # Each conditional has df=78 and SE=1. This family level gives an upper-tail
    # t critical value clearly above 1, so both intervals strictly contain zero;
    # exact contact with zero is covered by the next test.
    cells = _mean_cells((0.0, 1.0, 1.0, 0.0), (1.0,) * 4, (780.0,) * 4)
    evidence = _evidence(saved_pair, cells, alpha=0.5)
    off, on, _ = evaluate_interaction_scan(_capture(evidence)).rows

    assert off.estimate is not None and on.estimate is not None
    assert off.estimate > 0 > on.estimate
    for row in (off, on):
        assert row.lower is not None and row.upper is not None
        assert row.lower < 0 < row.upper
    assert off.decision == on.decision == "none_detected"


def test_interval_endpoint_equal_to_zero_is_not_detected_in_either_direction(saved_pair):
    # M2=n(n-1) gives SE=sqrt(2), df=78. The family tail is exactly 1/64.
    x = float(betaincinv(39, 0.5, 1 / 32))
    y = float(betainccinv(0.5, 39, 1 / 32))
    critical = math.sqrt(78) * math.sqrt(y) / math.sqrt(x)
    width = Fraction(critical) * Fraction(math.sqrt(2))
    hi = float(width)
    lo = float(width - Fraction(hi))
    cells = _mean_cells((-lo, hi, hi, -lo), (2.0,) * 4, (1560.0,) * 4)
    evidence = _evidence(saved_pair, cells, alpha=3 / 32)
    off, on, _ = evaluate_interaction_scan(_capture(evidence)).rows

    assert off.lower == on.upper == 0.0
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
                        _residual_value(coefficient=str(residual >> shift), exponent=shift)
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


_MEAN_COUNTS = (40, 60, 80, 100)
_MEANS = (10, 14, 13, 12)


def _dyadic(value: Fraction):
    numerator = value.numerator
    shift = (numerator & -numerator).bit_length() - 1 if numerator else 0
    return _residual_value(
        coefficient=str(numerator >> shift),
        exponent=shift - (value.denominator.bit_length() - 1),
    )


def _moment_fields(values):
    exact = tuple(Fraction(value) for value in values)
    n = len(exact)
    if not n:
        return {
            "n_assigned": 0,
            "n_observed": 0,
            "n_missing": 0,
            "n_pending": 0,
            "anchor": None,
            "residual_sum": None,
            "m2": None,
        }
    anchor = min(exact)
    mean = sum(exact) / n
    return {
        "n_assigned": n,
        "n_observed": n,
        "n_missing": 0,
        "n_pending": 0,
        "anchor": float(anchor),
        "residual_sum": _dyadic(sum((value - anchor for value in exact), Fraction())),
        "m2": float(sum((value - mean) ** 2 for value in exact)),
    }


def _configured_capture(family, name="A", *, signed_values=None, counts=_MEAN_COUNTS):
    plan = family.plan_for(name)
    observed = observed_inventory(plan.inventory, cutoff=plan.scope.cutoff)
    pairs = []
    for candidate in plan.candidates:
        study = (
            family.study_for(plan.scope.focal.entry.identity, candidate.entry.identity)
            if isinstance(candidate, ScanCandidate)
            else None
        )
        if study is None or candidate.reasons:
            pairs.append(
                PairInput(
                    candidate=candidate,
                    value=UnavailablePair(reasons=candidate.reasons),
                )
            )
            continue
        cells = []
        for metric in study.metrics:
            for index, (bits, n, mean) in enumerate(zip(_CELL_IDS, counts, _MEANS, strict=True)):
                if metric.kind == "binary_mean":
                    values = (0.0, 1.0) * (n // 2)
                    successes = n // 2
                else:
                    values = (
                        signed_values[index]
                        if signed_values is not None
                        else (float(mean - 1), float(mean + 1)) * (n // 2)
                    )
                    successes = None
                cells.append(
                    OverlapMomentCell(
                        metric=metric.name,
                        cell=bits,
                        n_success=successes,
                        **_moment_fields(values),
                    )
                )
        assigned_counts = {cell.cell: cell.n_assigned for cell in cells}
        target = sum(assigned_counts.values())
        base = _assignment_evidence(study, plan.scope.cutoff)
        evidence = JointAssignmentEvidence.model_validate(
            base.model_copy(
                update={
                    "eligibility_counts": (0, 0, 0, target),
                    "gate_counts": (target, *(0,) * 24),
                    "delivery_counts": tuple(
                        delivery.model_copy(
                            update={
                                "n_matching": assigned_counts.get(delivery.cell, 0),
                                "n_without_delivery": 0,
                                "n_inconsistent": 0,
                            }
                        )
                        for delivery in base.delivery_counts
                    ),
                    "cells": tuple(cells),
                }
            )
        )
        pairs.append(
            PairInput(
                candidate=candidate,
                value=CapturedAssignmentPair(
                    evidence=evidence, focal_side="A" if study.a.experiment == name else "B"
                ),
            )
        )
    return ScanCapture(
        plan=plan,
        observed_inventory=observed,
        coverage="complete" if plan.matches_observed_roster(observed) else "partial",
        pairs=tuple(pairs),
    )


def _mean_interval(means, counts, m2, weights, *, alpha, members):
    point = float(sum(Fraction(mean) * weight for mean, weight in zip(means, weights, strict=True)))
    terms = [
        (Fraction(ss) * weight**2 / (n * (n - 1)), n - 1)
        for n, ss, weight in zip(counts, m2, weights, strict=True)
        if weight
    ]
    variance = sum(value for value, _ in terms)
    df = float(variance**2 / sum(value**2 / dof for value, dof in terms))
    se = math.sqrt(variance)
    radius = t.isf(alpha / (2 * members), df) * se
    return point, se, df, point - radius, point + radius


def _fieller_interval(control, treated, nc, nt, m2c, m2t, *, alpha, members):
    critical = Fraction(float(t.isf(alpha / (2 * members), min(nc, nt) - 1)))
    baseline, effect = Fraction(control), Fraction(treated) - Fraction(control)
    vc = critical**2 * Fraction(m2c) / (nc * (nc - 1))
    vt = critical**2 * Fraction(m2t) / (nt * (nt - 1))
    a, b, c = baseline**2 - vc, -2 * (effect * baseline + vc), effect**2 - vc - vt
    with localcontext() as context:
        context.prec = 80

        def decimal(value):
            return Decimal(value.numerator) / Decimal(value.denominator)

        root = decimal(b * b - 4 * a * c).sqrt()
        return (
            float((-decimal(b) - root) / (2 * decimal(a))),
            float((-decimal(b) + root) / (2 * decimal(a))),
        )


def _assert_configured_intervals(scan, *, protected):
    metric = "spend"
    for detail in scan.details:
        if detail.evidence is None:
            continue
        raw = tuple(
            row
            for row in scan.rows
            if row.key.pair == detail.candidate.key and row.key.metric == metric
        )
        relative = tuple(
            row
            for row in scan.relative_rows
            if row.key.pair == detail.candidate.key and row.key.metric == metric
        )
        indices = ((0, 1), (2, 3)) if detail.focal_side == "A" else ((0, 2), (1, 3))
        intervals = []
        for row, relative_row, (control, treated) in zip(
            raw[:2], relative[:2], indices, strict=True
        ):
            weights = tuple(int(i == treated) - int(i == control) for i in range(4))
            expected = _mean_interval(
                _MEANS,
                _MEAN_COUNTS,
                _MEAN_COUNTS,
                weights,
                alpha=0.025,
                members=protected,
            )
            assert (row.estimate, row.se, row.df, row.lower, row.upper) == pytest.approx(
                expected, rel=2e-12, abs=2e-14
            )
            interval = _fieller_interval(
                _MEANS[control],
                _MEANS[treated],
                _MEAN_COUNTS[control],
                _MEAN_COUNTS[treated],
                _MEAN_COUNTS[control],
                _MEAN_COUNTS[treated],
                alpha=0.025,
                members=protected,
            )
            assert (relative_row.lower, relative_row.upper) == pytest.approx(
                interval, rel=2e-12, abs=2e-14
            )
            assert relative_row.estimate == pytest.approx(
                float(Fraction(_MEANS[treated], _MEANS[control]) - 1)
            )
            intervals.append(interval)
            wrong = _mean_interval(
                _MEANS,
                _MEAN_COUNTS,
                _MEAN_COUNTS,
                weights,
                alpha=0.025,
                members=scan.plan.family_size,
            )
            assert row.lower < wrong[-2] and row.upper > wrong[-1]
            wrong_relative = _fieller_interval(
                _MEANS[control],
                _MEANS[treated],
                _MEAN_COUNTS[control],
                _MEAN_COUNTS[treated],
                _MEAN_COUNTS[control],
                _MEAN_COUNTS[treated],
                alpha=0.025,
                members=scan.plan.family_size,
            )
            assert relative_row.lower < wrong_relative[0] and relative_row.upper > wrong_relative[1]
        expected = _mean_interval(
            _MEANS,
            _MEAN_COUNTS,
            _MEAN_COUNTS,
            (1, -1, -1, 1),
            alpha=0.025,
            members=protected,
        )
        assert (
            raw[-1].estimate,
            raw[-1].se,
            raw[-1].df,
            raw[-1].lower,
            raw[-1].upper,
        ) == pytest.approx(expected, rel=2e-12, abs=2e-14)
        assert (relative[-1].lower, relative[-1].upper) == pytest.approx(
            (intervals[1][0] - intervals[0][1], intervals[1][1] - intervals[0][0]),
            rel=2e-12,
            abs=2e-14,
        )
        (off_control, off_treated), (on_control, on_treated) = indices
        expected_lift = Fraction(_MEANS[on_treated], _MEANS[on_control]) - Fraction(
            _MEANS[off_treated], _MEANS[off_control]
        )
        assert relative[-1].estimate == pytest.approx(float(expected_lift), rel=2e-12)


@pytest.mark.parametrize("unavailable", [False, True])
def test_configured_raw_and_relative_intervals_use_72_slots_after_replay(unavailable):
    family = _family(unavailable="D" if unavailable else None)
    capture = _configured_capture(family)
    restored = ScanCapture.model_validate_json(capture.model_dump_json())
    for value in (capture, restored):
        scan = evaluate_interaction_scan(value)
        assert (scan.plan.family_size, scan.plan.adjustment_size) == (18, 72)
        assert scan.plan.scope.alpha == 0.025
        _assert_configured_intervals(scan, protected=72)
        retained = InteractionScan.model_validate_json(scan.model_dump_json())
        assert retained == scan
        assert scan_estimation.retain_relative_rows(retained) is retained
        assert all(
            isinstance(detail.evidence, AssignmentEvidenceRef)
            for detail in scan.details
            if detail.evidence is not None
        )
        if unavailable:
            assert all(
                row.estimate is None
                for row in scan.rows
                if isinstance(row.key.pair.candidate, ExperimentIdentity)
                and row.key.pair.candidate.experiment_id == "D"
            )


def test_asymmetric_configured_focal_views_use_63_not_local_times_four():
    family = _family(_definitions(one_metric=("A",)))
    scans = tuple(evaluate_interaction_scan(_configured_capture(family, name)) for name in "ABCD")
    assert tuple(scan.plan.family_size for scan in scans) == (9, 18, 18, 18)
    assert {scan.plan.adjustment_family_id for scan in scans} == {family.adjustment_family_id}
    for scan in scans:
        assert scan.plan.configured_family is not None
        assert scan.plan.configured_family.family_members == family.family_members
        _assert_configured_intervals(scan, protected=63)
        row = next(row for row in scan.rows if row.key.metric == "spend")
        detail = next(detail for detail in scan.details if detail.candidate.key == row.key.pair)
        control, treated = (0, 1) if detail.focal_side == "A" else (0, 2)
        weights = tuple(int(i == treated) - int(i == control) for i in range(4))
        wrong = _mean_interval(
            _MEANS,
            _MEAN_COUNTS,
            _MEAN_COUNTS,
            weights,
            alpha=0.025,
            members=scan.plan.family_size * 4,
        )
        assert abs(row.lower - wrong[-2]) > 1e-4
        wrong_relative = _fieller_interval(
            _MEANS[control],
            _MEANS[treated],
            _MEAN_COUNTS[control],
            _MEAN_COUNTS[treated],
            _MEAN_COUNTS[control],
            _MEAN_COUNTS[treated],
            alpha=0.025,
            members=scan.plan.family_size * 4,
        )
        relative = next(value for value in scan.relative_rows if value.key == row.key)
        assert abs(relative.lower - wrong_relative[0]) > 1e-5


@pytest.mark.parametrize("baseline", [0.0, -1.0, 0.01])
def test_configured_relative_baseline_refusals_do_not_erase_the_other_effect(baseline):
    family = _family()
    values = tuple(
        (float(mean - 1), float(mean + 1)) * (n // 2)
        for mean, n in zip((baseline, 2.0, 13.0, 12.0), _MEAN_COUNTS, strict=True)
    )
    scan = evaluate_interaction_scan(_configured_capture(family, signed_values=values))
    rows = tuple(row for row in scan.relative_rows if row.key.metric == "spend")[:3]
    expected = "relative_baseline_nonpositive" if baseline <= 0 else "relative_baseline_uncertain"
    assert rows[0].reasons[-1] == ScanReason(code=expected, cell="00")
    assert rows[0].estimate is rows[2].estimate is None
    assert rows[1].lower is not None


def test_claim_free_signed_moments_keep_exact_cancellation_and_assignment_identity():
    family = _family()
    values = tuple(
        tuple(value + offset for value in (-1e16, 1e16, 1.0, 0.0)) * (n // 4)
        for offset, n in zip((0.0, 2.0, 3.0, 4.0), _MEAN_COUNTS, strict=True)
    )
    exact_means = tuple(sum(map(Fraction, group)) / len(group) for group in values)
    assert exact_means == (Fraction(1, 4), Fraction(9, 4), Fraction(15, 4), Fraction(17, 4))
    capture = _configured_capture(family, signed_values=values)
    scan = evaluate_interaction_scan(ScanCapture.model_validate_json(capture.model_dump_json()))
    rows = tuple(row for row in scan.rows if row.key.metric == "spend")[:3]
    assert tuple(row.estimate for row in rows) == (2.0, 0.5, -1.5)
    reference = next(detail.evidence for detail in scan.details if detail.evidence is not None)
    assert isinstance(reference, AssignmentEvidenceRef)
    assert reference.evidence_sha256 == capture.pairs[0].value.evidence.evidence_sha256
    assert not {"plan_sha256", "family_sha256"} & reference.model_dump().keys()


def _joint_cells(family, *, empty_all_on=False, lower_order=False):
    cells_by_set = {}
    for descriptor in family.set_studies:
        declaration, study = descriptor.declaration, descriptor.study
        cells = []
        if study is not None:
            for metric in study.metrics:
                for bits in declaration.assignments:
                    a, b, c, d, e = map(int, bits.ljust(5, "0"))
                    change = (
                        4 * a + 8 * a * b * d
                        if lower_order
                        else 4 * a
                        + 2 * b
                        + c
                        + 2 * d
                        + e
                        + a * b * (1 - 6 * c)
                        + a * b * c * d
                        + a * b * c * d * e
                    )
                    empty = empty_all_on and len(bits) == 5 and bits == "11111"
                    n = 0 if empty else 100
                    if metric.kind == "binary_mean":
                        successes = 0 if empty else 30 + change
                        values = (0.0,) * (n - successes) + (1.0,) * successes
                    else:
                        successes = None
                        values = (float(9 + change), float(11 + change)) * (n // 2)
                    cells.append(
                        CombinationCell(
                            metric=metric.name,
                            cell=bits,
                            n_success=successes,
                            **_moment_fields(values),
                        )
                    )
        if study is not None:
            cells_by_set[declaration] = tuple(cells)
    return cells_by_set


def test_configured_combinations_keep_210_slots_and_only_empty_cell_dependents_refuse():
    requested = tuple(
        ("A", *others) for width in (2, 3, 4) for others in combinations("BCDE", width)
    )
    family = _family(_definitions(names=tuple("ABCDE")), combinations=requested)
    capture = _configured_capture(family)
    plan = capture.plan
    cells = _joint_cells(family, empty_all_on=True)
    results = scan_estimation.evaluate_combinations(
        plan,
        cells,
        coverage=capture.coverage,
        observed=capture.observed_inventory,
    )
    assert plan.adjustment_size == 120 and plan.combination_family_size == 210
    assert len(results) == 22 and sum(len(result.rows) for result in results) == 210
    assert all(result.family_size == 210 for result in results)
    fourth = next(
        result
        for result in results
        if result.metric.name == "spend" and len(result.declaration.candidates) == 3
    )
    assert len(fourth.cells) == 16
    assert tuple(row.estimate for row in fourth.rows[-3:]) == (-6.0, -5.0, 1.0)
    expected = _mean_interval(
        (1,) * 16,
        (100,) * 16,
        (100,) * 16,
        (1,) * 16,
        alpha=0.025,
        members=210,
    )
    radius = expected[-1] - expected[0]
    change = fourth.rows[-1]
    assert (change.lower, change.upper) == pytest.approx((1 - radius, 1 + radius), rel=2e-12)
    for wrong_members in (120, 22):
        wrong = _mean_interval(
            (1,) * 16,
            (100,) * 16,
            (100,) * 16,
            (1,) * 16,
            alpha=0.025,
            members=wrong_members,
        )
        assert change.lower < 1 - (wrong[-1] - wrong[0])
    fifth = next(
        result
        for result in results
        if result.metric.name == "spend" and len(result.declaration.candidates) == 4
    )
    assert fifth.rows[-3].estimate == 1.0
    for row in (fifth.rows[-4], fifth.rows[-2], fifth.rows[-1]):
        assert row.estimate is row.lower is row.upper is row.decision is None
        assert row.reasons == (CombinationReason("empty_cell", "11111"),)
    missing = scan_estimation.evaluate_combinations(
        plan,
        dict(tuple(cells.items())[:-1]),
        coverage="complete",
        observed=capture.observed_inventory,
    )
    assert missing[:-2] == results[:-2]
    assert all(result.family_size == 210 and not result.cells for result in missing[-2:])
    assert all(
        row.reasons == (CombinationReason("joint_feed_missing"),)
        for result in missing[-2:]
        for row in result.rows
    )
    scan = evaluate_interaction_scan(capture).model_copy(update={"combinations": results})
    assert InteractionScan.model_validate_json(scan.model_dump_json()) == scan


def test_configured_four_way_zero_does_not_erase_lower_order_changes():
    family = _family(combinations=(("A", "B", "C", "D"),))
    capture = _configured_capture(family)
    results = scan_estimation.evaluate_combinations(
        capture.plan,
        _joint_cells(family, lower_order=True),
        coverage="complete",
        observed=capture.observed_inventory,
    )
    result = next(result for result in results if result.metric.name == "spend")
    effects = {row.assignment: row.estimate for row in result.rows if row.kind == "effect"}
    assert effects == {
        "000": 4,
        "001": 4,
        "010": 4,
        "011": 4,
        "100": 4,
        "101": 12,
        "110": 4,
        "111": 12,
    }
    assert tuple(row.estimate for row in result.rows[-3:]) == (0.0, 0.0, 0.0)
    binary = next(result for result in results if result.metric.name == "purchase")
    binary_effects = {row.assignment: row.estimate for row in binary.rows if row.kind == "effect"}
    for c in "01":
        for d, expected in (("0", 0.0), ("1", 0.08)):
            off, on = binary_effects[f"0{c}{d}"], binary_effects[f"1{c}{d}"]
            assert off is not None and on is not None
            assert on - off == pytest.approx(expected)
    assert tuple(row.estimate for row in binary.rows[-3:]) == (0.0, 0.0, 0.0)


def test_unresolved_configured_sets_keep_requested_rows_reasons_and_full_budget():
    from increment.overlap import analyze_interaction_scan
    from tests.test_interaction_history_contract import _external_row

    requested = tuple(
        ("A", *others) for width in (2, 3, 4) for others in combinations("BCDE", width)
    )
    family = _family(
        _definitions(names=tuple("ABCDE")),
        rows=tuple(_external_row(name) for name in "ABCD"),
        combinations=requested,
    )
    capture = _configured_capture(family)
    results = scan_estimation.evaluate_combinations(
        capture.plan,
        _joint_cells(family),
        coverage=capture.coverage,
        observed=capture.observed_inventory,
    )
    unresolved = tuple(
        result for result in results if isinstance(result.declaration, ConfiguredSetKey)
    )
    assert len(unresolved) == 14
    assert all(result.family_size == 210 for result in results)
    assert sum(len(result.rows) for result in results) == 210
    for result in unresolved:
        assert not result.cells
        assert len(result.rows) == len(result.declaration.contrasts)
        assert all(
            row.estimate is None and CombinationReason("archive_missing") in row.reasons
            for row in result.rows
        )
    retained = analyze_interaction_scan(capture)
    assert len(retained.combinations) == 22
    assert tuple(result.declaration for result in retained.combinations) == tuple(
        result.declaration for result in results
    )
    assert InteractionScan.model_validate_json(retained.model_dump_json()) == retained


def test_configured_combination_coverage_suppresses_intervals_without_registration_claims():
    family = _family(combinations=(("A", "B", "C"),))
    capture = _configured_capture(family)
    cells = _joint_cells(family)
    complete = scan_estimation.evaluate_combinations(
        capture.plan,
        cells,
        coverage="complete",
        observed=capture.observed_inventory,
    )
    assert all(row.lower is not None for result in complete for row in result.rows)
    for observed in (None, capture.observed_inventory.model_copy(update={"coverage": "partial"})):
        incomplete = scan_estimation.evaluate_combinations(
            capture.plan,
            cells,
            coverage="complete",
            observed=observed,
        )
        assert all(
            row.estimate is not None and row.lower is row.upper is row.decision is None
            for result in incomplete
            for row in result.rows
        )
        assert all(
            row.reasons == (CombinationReason("incomplete_inventory"),)
            for result in incomplete
            for row in result.rows
        )
    assert capture.plan.combination_registration is None


@pytest.mark.parametrize("defect", ["duplicate", "study", "unknown"])
@pytest.mark.integration
def test_configured_combination_receipts_cannot_be_rebound_to_another_study(shared_source, defect):
    with shared_source(combinations=(("A", "B", "C"),)) as (source, request, _, _, _):
        acquired = capture_history(source, request)
    capture = acquired.capture
    receipts = acquired.combinations
    expected = "duplicate_combination"
    if defect == "duplicate":
        supplied = (*receipts, receipts[0])
    else:
        item = receipts[0]
        declaration = item.declaration
        study_sha256 = "0" * 64
        if defect == "unknown":
            other = next(
                pair.candidate.entry.identity
                for pair in capture.pairs
                if pair.candidate.entry.identity.experiment_id == "D"
            )
            declaration = declaration.model_copy(
                update={"candidates": (*declaration.candidates[:-1], other)}
            )
            expected = "unknown_combination"
        else:
            expected = "study_mismatch"
        supplied = (
            _with_receipt_changes(item, declaration=declaration, study_sha256=study_sha256),
        )
    with pytest.raises(CodedError) as caught:
        scan_estimation._evaluate_configured_combinations(
            capture.plan,
            supplied,
            coverage="complete",
            observed=capture.observed_inventory,
        )
    assert caught.value.context == {"field": "combination_cells", "reason": expected}


def test_claim_free_and_legacy_cells_share_estimates_counts_and_original_provenance(saved_pair):
    family = _family()
    automatic = evaluate_interaction_scan(_configured_capture(family, counts=(40,) * 4))
    manual_evidence = _evidence(
        saved_pair,
        _mean_cells((9.0, 13.0, 12.0, 11.0), (1.0,) * 4, (40.0,) * 4),
        alpha=0.025,
    )
    manual = evaluate_interaction_scan(_capture(manual_evidence, candidates=3, other_metric=True))
    automatic_rows = tuple(row for row in automatic.rows if row.key.metric == "spend")[:3]
    manual_rows = _captured_rows(manual)
    assert tuple(row.estimate for row in automatic_rows) == (4.0, -1.0, -5.0)
    for actual, legacy in zip(automatic_rows, manual_rows, strict=True):
        assert (actual.estimate, actual.se, actual.df, actual.cells, actual.availability) == (
            legacy.estimate,
            legacy.se,
            legacy.df,
            legacy.cells,
            legacy.availability,
        )
        assert actual.lower < legacy.lower and actual.upper > legacy.upper
    assert manual.plan.family_size == manual.plan.adjustment_size == 18
    (legacy_reference,) = tuple(
        detail.evidence for detail in manual.details if detail.evidence is not None
    )
    assert isinstance(legacy_reference, PairEvidenceRef)
    assert legacy_reference.plan_sha256 == manual_evidence.plan.plan_sha256
    assert legacy_reference.family_sha256 == manual_evidence.plan.family_sha256
    assert legacy_reference.evidence_sha256 == manual_evidence.evidence_sha256
    assert all(isinstance(detail.evidence, AssignmentEvidenceRef) for detail in automatic.details)


def _with_receipt_changes(original, **changes):
    declaration = changes.get("declaration", original.declaration)
    study_sha256 = changes.get("study_sha256", original.study_sha256)
    cells = changes.get("cells", original.cells)
    reasons = changes.get("reasons", original.reasons)
    checksum = overlap_digest(
        "evidence",
        {
            "kind": "interaction_history.combination.v2",
            "declaration": declaration.model_dump(mode="json"),
            "study_sha256": study_sha256,
            "cells": [cell.model_dump(mode="json") for cell in cells],
            "reasons": [{"code": reason.code, "cell": reason.cell} for reason in reasons],
        },
    )
    return replace(original, **changes, evidence_sha256=checksum)


@pytest.mark.integration
def test_configured_joint_source_refusal_keeps_its_reason_on_every_requested_row(shared_source):
    with shared_source(combinations=(("A", "B", "C"),)) as (source, request, _, _, _):
        acquired = capture_history(source, request)
    capture = acquired.capture
    original = acquired.combinations[0]
    reasons = (CombinationReason("enrollment_timing_unavailable"),)
    receipt = _with_receipt_changes(original, cells=(), reasons=reasons)
    results = scan_estimation._evaluate_configured_combinations(
        capture.plan,
        (receipt,),
        coverage="complete",
        observed=capture.observed_inventory,
    )
    assert len(results) == 2 and sum(len(result.rows) for result in results) == 14
    assert all(result.family_size == 14 and result.cells == () for result in results)
    assert all(
        row.reasons == reasons and row.estimate is row.lower is row.upper is row.decision is None
        for result in results
        for row in result.rows
    )


@pytest.mark.integration
def test_delivery_conflicts_preserve_as_assigned_combination_estimates(shared_source):
    with shared_source(combinations=(("A", "B", "C"),)) as (source, request, _, _, _):
        acquired = capture_history(source, request)
    capture = acquired.capture
    original = acquired.combinations[0]
    reasons = (CombinationReason("delivery_conflicts"),)
    diagnostic = _with_receipt_changes(original, reasons=reasons)

    def evaluate(receipt):
        return scan_estimation._evaluate_configured_combinations(
            capture.plan,
            (receipt,),
            coverage="complete",
            observed=capture.observed_inventory,
        )

    expected = tuple(row for result in evaluate(original) for row in result.rows)
    actual = tuple(row for result in evaluate(diagnostic) for row in result.rows)
    assert sum(row.estimate is not None for row in actual) == 14
    for observed, reference in zip(actual, expected, strict=True):
        assert (observed.estimate, observed.lower, observed.upper) == pytest.approx(
            (reference.estimate, reference.lower, reference.upper)
        )
        assert observed.availability == reference.availability
        assert observed.decision == reference.decision
        assert observed.reasons == (*reasons, *reference.reasons)
