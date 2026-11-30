"""The Explore interaction fragments keep the selected pair and its stored evidence together."""

from __future__ import annotations

import re
from html import unescape
from itertools import product

import pytest

pytest.importorskip("coeftable")
pytest.importorskip("marimo")

from typing import Any

from pydantic import TypeAdapter

from increment.estimation.interaction_scan import evaluate_combinations, evaluate_interaction_scan
from increment.semantics.interaction_scan import (
    CombinationCell,
    CombinationRegistration,
    InteractionCombination,
    InteractionScan,
    PairDetail,
    PairInput,
    ScanCapture,
    ScanReason,
    ScanRow,
    UnavailablePair,
)
from increment.semantics.overlap import CellId, OverlapEvidence
from tests.test_interaction_scan_contract import (
    SAVE,
    declared_inventory,
    freeze,
    inventory_entry,
    observed_inventory,
)

pytestmark = pytest.mark.integration

_NAME = "<script>same & name</script>"
_CELLS: tuple[CellId, ...] = ("00", "10", "01", "11")


def _legacy_cell(**payload: Any) -> Any:
    annotation = OverlapEvidence.model_fields["cells"].annotation
    assert annotation is not None
    return TypeAdapter[Any](annotation).validate_python((payload,))[0]


def _binary_cell(cell: CellId, n: int, k: int | None) -> Any:
    return _legacy_cell(
        metric="save",
        cell=cell,
        n_assigned=n,
        n_observed=n,
        n_missing=0,
        n_pending=0,
        n_success=k,
        anchor=0.0 if n else None,
        mean_delta=k / n if k is not None and n else None,
        m2=k * (n - k) / n if k is not None and n else None,
    )


@pytest.fixture(scope="module")
def _scan() -> InteractionScan:
    first = inventory_entry("cards").model_copy(update={"display_name": _NAME})
    second = inventory_entry("tips")
    second = second.model_copy(
        update={
            "display_name": _NAME,
            "identity": second.identity.model_copy(update={"revision": "r2"}),
        }
    )
    scale = SAVE.model_copy(update={"name": "revenue", "unit": "USD/account", "kind": "mean"})
    plan = freeze(declared_inventory(first, second), metrics=(SAVE, scale))
    cells = (
        (
            *(
                _binary_cell(cell, 10_000, k)
                for cell, k in zip(_CELLS, (3_100, 3_400, 3_000, 2_800), strict=True)
            ),
            _legacy_cell(
                metric="revenue",
                cell="00",
                n_assigned=2,
                n_observed=2,
                n_missing=0,
                n_pending=0,
                n_success=None,
                anchor=25.0,
                mean_delta=2.5,
                m2=12.5,
            ),
        ),
        (
            _binary_cell("00", 50, 0),
            _binary_cell("10", 127, 1).model_copy(
                update={
                    "n_assigned": 131,
                    "n_missing": 4,
                    "anchor": None,
                    "mean_delta": None,
                    "m2": None,
                }
            ),
            _binary_cell("01", 60, 0),
            _binary_cell("11", 0, None),
        ),
    )
    details = tuple(
        PairDetail(
            candidate=candidate,
            status="captured",
            reasons=(),
            focal_side=side,
            evidence=None,
            eligibility_counts=None,
            gate_counts=None,
            delivery_counts=(),
            cells=groups,
        )
        for candidate, side, groups in zip(plan.candidates, ("A", "B"), cells, strict=True)
    )
    rates = iter(
        (
            (0.03, 0.01163917, 0.04836083),
            (-0.02, -0.03779279, -0.00220721),
            (-0.05, -0.07556624, -0.02443376),
        )
    )
    amounts = iter(((2.0, -1.0, 3.0), (6.0, -1.6e308, 1.6e308), (4.0, -2.0, 12.0)))
    rows = []
    for key in plan.family_members:
        if key.metric == "save" and key.pair.candidate == first.identity:
            estimate, lower, upper = next(rates)
            availability, reasons, decision = "decided", (), "detected"
        elif key.metric == "revenue" and key.pair.candidate == first.identity:
            estimate, lower, upper = next(amounts)
            availability = "fitted_small" if key.contrast == "focal_given_other_on" else "decided"
            reasons = (
                (ScanReason(code="small_cell", cell="11"),)
                if availability == "fitted_small"
                else ()
            )
            decision = None if reasons else "none_detected"
        elif key.metric == "revenue" and key.contrast == "interaction":
            estimate, lower, upper = -5.0, -7.0, -3.0
            availability, reasons, decision = "decided", (), "detected"
        elif key.metric == "save" and key.contrast == "focal_given_other_off":
            estimate, lower, upper = 0.0, None, None
            availability, reasons, decision = (
                "point_only",
                (ScanReason(code="zero_cell_variance", cell="00"),),
                None,
            )
        else:
            estimate = lower = upper = decision = None
            availability = "unavailable"
            reasons = (
                ScanReason(code="empty_cell", cell="11"),
                ScanReason(code="missing_outcomes", cell="10"),
            )
        rows.append(
            ScanRow(
                key=key,
                estimate=estimate,
                se=None,
                df=None,
                lower=lower,
                upper=upper,
                availability=availability,
                reasons=reasons,
                cells=(),
                evidence_sha256=None,
                decision=decision,
            )
        )
    return InteractionScan(
        plan=plan,
        capture_id="a" * 64,
        observed_inventory=observed_inventory(plan.inventory),
        coverage="complete",
        rows=tuple(rows),
        details=details,
    )


def _text(markup: str) -> str:
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", markup)).split())


def _accessible_numbers(markup: str) -> str:
    exposed = re.sub(r"<svg\b[^>]*>.*?</svg>", "", markup, flags=re.S)
    assert not re.search(r'\baria-hidden="true"|<[^>]+\shidden[\s=>]', exposed)
    return _text(exposed)


def _candidate_row(markup: str, pair_id: str) -> str:
    (row,) = [
        row
        for row in re.findall(r"<tr\b[^>]*>.*?</tr>", markup, re.S)
        if f'data-inc-pair-id="{pair_id}"' in row
    ]
    assert re.search(r'<button\b[^>]*\btype="button"', row)
    return row


def _assignment_rows(markup: str) -> list[tuple[str, ...]]:
    return [
        tuple(map(_text, re.findall(r"<(?:th|td)\b[^>]*>(.*?)</(?:th|td)>", row, re.S)))
        for row in re.findall(r'<tr data-inc-cell="(?:00|10|01|11)">(.*?)</tr>', markup, re.S)
    ]


_NUMBER = r"[+−]?\d[\d,]*(?:\.\d+)?(?:e[+−-]?\d+)?"
_NUMERIC_CELL = re.compile(rf"(?:N/A|—|{_NUMBER}(?: \[{_NUMBER}, {_NUMBER}\])?)?")
_UNIT = re.compile(r"\(([^()]+)\)$")


def _estimate_columns(markup: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Each estimate table's heading with its (row label, estimate cell) pairs."""
    tables = []
    for table in re.findall(r"<table\b.*?</table>", markup, re.S):
        headings = [_text(cell) for cell in re.findall(r"<th\b[^>]*>(.*?)</th>", table, re.S)]
        index = next(
            (
                i
                for i, heading in enumerate(headings)
                if heading.startswith(("Estimate", "Change in"))
            ),
            None,
        )
        if index is None:
            continue
        body = re.search(r"<tbody\b[^>]*>(.*?)</tbody>", table, re.S)
        assert body is not None
        rows = [
            [_text(cell) for cell in re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.S)]
            for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", body.group(1), re.S)
        ]
        tables.append((headings[index], [(row[0], row[index]) for row in rows if row[index]]))
    return tables


def _rendered_fragments(packet: dict) -> list[str]:
    scales = [packet, *([packet["relative"]] if packet.get("relative") else [])]
    return [
        markup for scale in scales for markup in (scale["overview"], *scale["details"].values())
    ]


def _interaction_packets(
    scan: InteractionScan, *, neutral: bool = False, saved: bool = False, whole: bool = False
):
    from dataclasses import replace

    from increment.dashboard import dashboard_html
    from increment.estimation.interaction_scan import retain_relative_rows
    from tests.dashboard_snapshots import experiment_for
    from tests.dashboard_snapshots import snapshot as make_snapshot
    from tests.test_dashboard_capture import _page_payload

    base = make_snapshot()
    names = {base.metrics[0].name: "save", base.metrics[1].name: "revenue"}
    snapshot = make_snapshot(
        metrics=tuple(
            model.model_copy(
                update={"name": names[model.name]}
                | ({"preferred_direction": "neutral"} if neutral else {})
            )
            for model in base.metrics[:2]
        ),
        group_data=tuple(
            replace(group, metric=names[group.metric])
            for group in base.group_data
            if group.metric in names
        ),
        primary_metric="save",
        interactions=scan if saved else retain_relative_rows(scan),
    )
    page = dashboard_html(experiment_for(snapshot), snapshot=snapshot)
    payload = _page_payload(page)
    return payload if whole else payload["interactions"]


def test_same_name_buttons_open_their_own_four_cell_evidence(_scan):
    packets = _interaction_packets(_scan)
    packet = packets["metrics"]["save"]
    overview, details = packet["overview"], packet["details"]

    first, second = (detail.candidate.key.pair_id for detail in _scan.details)
    assert tuple(details) == (first, second)
    assert [
        (issue["code"], issue.get("pair"), issue.get("metric")) for issue in packets["health"]
    ] == [("missing_outcomes", second, "save")]
    for pair, revision in ((first, "r1"), (second, "r2")):
        row = _candidate_row(overview, pair)
        assert _NAME in _text(row)
        assert "<script>" not in row
        assert revision in _text(row)
    assert [row[1:4] for row in _assignment_rows(details[first])] == [
        ("10,000", "10,000", "3,100"),
        ("10,000", "10,000", "3,400"),
        ("10,000", "10,000", "3,000"),
        ("10,000", "10,000", "2,800"),
    ]
    second_rows = _assignment_rows(details[second])
    # Source A/B is transposed for the second pair, not the actual counts.
    assert [row[1:4] for row in second_rows] == [
        ("50", "50", "0"),
        ("60", "60", "0"),
        ("131", "127", "1"),
        ("0", "0", "—"),
    ]
    assert "missing" in second_rows[2][-1].lower()
    assert "assigned" in second_rows[-1][-1].lower()
    assert {"Focal experiment", "Other experiment", "Metric", "Outcome window", "Target"} <= set(
        re.findall(r"<dt>(.*?)</dt>", details[second])
    )


def test_stored_rate_numbers_and_absence_are_visible_in_both_levels(_scan):
    packet = _interaction_packets(_scan)["metrics"]["save"]
    overview, details = packet["overview"], packet["details"]

    first, second = tuple(details)
    first_row = _accessible_numbers(_candidate_row(overview, first))
    first_detail = _accessible_numbers(details[first])
    assert "−5 [−7.56, −2.44]" in first_row and "−5 [−7.56, −2.44]" in first_detail
    assert "How " + _NAME + " changed Same name’s effect on save" in first_detail
    for number in ("+3 [+1.16, +4.84]", "−2 [−3.78, −0.22]"):
        assert number in first_detail
    unavailable = _candidate_row(overview, second)
    assert "Couldn’t estimate · nobody was assigned both on" in _text(unavailable)
    assert "<svg" not in unavailable
    detail = details[second]
    assert "Estimate only · no interval" in _text(detail)
    point_only = next(
        row for row in re.findall(r"<tr\b[^>]*>.*?</tr>", detail, re.S) if "Estimate only" in row
    )
    assert re.search(r">0</span>", point_only)
    assert "<svg " in point_only and "<polygon" not in point_only


def test_legacy_saved_scan_keeps_absolute_estimates_without_saved_relative_rows(_scan):
    legacy = InteractionScan.model_validate_json(_scan.model_dump_json(exclude={"relative_rows"}))
    packet = _interaction_packets(legacy, saved=True)["metrics"]["save"]
    pair = legacy.details[0].candidate.key.pair_id
    comparison = _accessible_numbers(packet["details"][pair])
    assert "−5 [−7.56, −2.44]" in comparison


def test_relative_pair_shows_its_own_lifts_and_supported_metric_direction(_scan):
    packet = _interaction_packets(_scan)["metrics"]["save"]
    relative = packet["relative"]
    overview, details = relative["overview"], relative["details"]

    (first, second) = tuple(detail.candidate.key.pair_id for detail in _scan.details)
    comparison = _accessible_numbers(details[first])
    assert "How " + _NAME + " changed Same name’s lift" in comparison
    assert re.search(r"\+9\.7 \[\+[\d.]+, \+[\d.]+\]", comparison)
    assert "−6.7" in comparison
    assert "−16.3 [" in comparison
    detected = _candidate_row(overview, first)
    overview_numbers = _accessible_numbers(detected)
    assert "−16.3 [" in overview_numbers and "%" not in overview_numbers
    assert re.search(r'<rect\b[^>]+\bfill="var\(--inc-dashboard-theme-accent,', detected)
    assert "Favorable" in comparison and "Unfavorable" in comparison
    assert "Lower with other on" in comparison
    assert "baseline is zero or negative" in _accessible_numbers(details[second])


def test_neutral_metrics_show_detected_sign_without_judging_it(_scan):
    packet = _interaction_packets(_scan, neutral=True)["metrics"]["save"]
    pair = _scan.details[0].candidate.key.pair_id
    for markup in (packet["details"][pair], packet["relative"]["details"][pair]):
        comparison = _accessible_numbers(markup)
        assert "Increase detected" in comparison and "Decrease detected" in comparison
        assert "Favorable" not in comparison and "Unfavorable" not in comparison


def test_outlying_stored_bound_shares_an_unclipped_axis_and_small_fit_keeps_interval(_scan):
    packet = _interaction_packets(_scan)["metrics"]["revenue"]
    overview, details = packet["overview"], packet["details"]

    first, second = tuple(details)
    detail = details[first]
    assert "USD/account" in _text(overview) and "USD/account" in _text(detail)
    assert "None detected" in _text(_candidate_row(overview, first))
    assert "insufficient evidence" in _text(detail).lower()
    assert "−1.6e+308" in _text(detail) and "+1.6e+308" in _text(detail)
    assert "−5 [−7, −3]" in _accessible_numbers(_candidate_row(overview, second))
    assert _assignment_rows(detail)[0][1:4] == ("2", "2", "27.5")
    axes = [re.findall(r"<text\b[^>]*>([^<]+)</text>", fragment) for fragment in (overview, detail)]
    assert axes[0] and axes[0] == axes[1]
    assert "1.6e+308" in " ".join(axes[0])
    for fragment in (overview, detail):
        assert "<line " in fragment and "<rect " in fragment
        assert re.search(r"\b(?:nan|inf)\b|<polygon|<linearGradient", fragment, re.I) is None
        assert re.search(r'<svg\b[^>]*\baria-hidden="true"', fragment)


def test_four_way_nondetection_does_not_claim_pairwise_interactions_stay_the_same():
    entries = tuple(
        inventory_entry(name).model_copy(update={"display_name": name}) for name in ("B", "C", "D")
    )
    plan = freeze(declared_inventory(*entries))
    registered_at = plan.inventory.frozen_at
    assert registered_at is not None
    declared = InteractionCombination(
        candidates=tuple(entry.identity for entry in entries),
        joint_assignment="independent_unit_bernoulli",
    )
    registration = CombinationRegistration(
        registered_at=registered_at,
        scope=plan.scope,
        combinations=(declared,),
        metrics=plan.metrics,
    )
    plan = plan.model_copy(update={"combination_registration": registration})
    observed = observed_inventory(plan.inventory).model_copy(
        update={"combination_registration_sha256": registration.registration_id}
    )
    cells = []
    for a, b, c, d in product((0, 1), repeat=4):
        successes = 3000 + 400 * a + 800 * a * b * d
        cells.append(
            CombinationCell(
                metric="save",
                cell=f"{a}{b}{c}{d}",
                n_assigned=10_000,
                n_observed=10_000,
                n_missing=0,
                n_pending=0,
                n_success=successes,
                anchor=0.0,
                residual_sum={"coefficient": str(successes // 8), "exponent": 3},
                m2=successes * (10_000 - successes) / 10_000,
            )
        )
    (result,) = evaluate_combinations(
        plan, {declared: tuple(cells)}, coverage="complete", observed=observed
    )
    effects = {
        row.assignment: row.estimate
        for row in result.rows
        if row.kind == "effect" and row.estimate is not None
    }
    for c in ("0", "1"):
        assert effects[f"1{c}1"] - effects[f"0{c}1"] == pytest.approx(0.08)
        assert effects[f"1{c}0"] - effects[f"0{c}0"] == pytest.approx(0.0, abs=1e-15)
    assert [row.estimate for row in result.rows[-3:]] == pytest.approx([0.0, 0.0, 0.0], abs=1e-15)
    assert result.rows[-1].decision == "none_detected"
    scan = evaluate_interaction_scan(
        ScanCapture(
            plan=plan,
            observed_inventory=observed,
            coverage="complete",
            pairs=tuple(
                PairInput(
                    candidate=candidate,
                    value=UnavailablePair(reasons=(ScanReason(code="pair_evidence_missing"),)),
                )
                for candidate in plan.candidates
            ),
        )
    ).model_copy(update={"combinations": (result,)})
    scan = InteractionScan.model_validate_json(scan.model_dump_json())
    (packet,) = _interaction_packets(scan)["metrics"]["save"]["combinations"]
    explanation = _text(packet["change"])
    assert "three-way interaction" in explanation
    assert all(name in explanation for name in ("Same name", "B", "C", "D"))
    assert "other interactions may still change" in explanation
    for markup in (packet["effects"], packet["change"]):
        columns = _estimate_columns(markup)
        assert columns
        for heading, rows in columns:
            assert _UNIT.search(heading), heading
            assert all(_NUMERIC_CELL.fullmatch(cell) for _, cell in rows), rows


@pytest.mark.parametrize("metric", ["save", "revenue"])
def test_estimate_cells_hold_numbers_and_the_unit_is_named_once(_scan, metric):
    packet = _interaction_packets(_scan)["metrics"][metric]
    for markup in _rendered_fragments(packet):
        columns = _estimate_columns(markup)
        assert columns
        for heading, rows in columns:
            assert rows
            for label, cell in rows:
                assert _NUMERIC_CELL.fullmatch(cell), (heading, label, cell)
            # One table states its unit in the heading, or in each row when the rows differ.
            assert _UNIT.search(heading) or all(_UNIT.search(label) for label, _ in rows), (
                heading,
                rows,
            )


def test_interaction_scope_states_the_cutoff_without_source_identifiers(_scan):
    packets = _interaction_packets(_scan)
    scope = _scan.plan.scope
    inventory = _scan.plan.inventory
    identifiers = {scope.source_id, inventory.universe_id, inventory.version} - {None}
    visible = [
        packets.get("status", ""),
        packets.get("scope", ""),
        *(
            text
            for packet in packets["metrics"].values()
            for text in (packet.get("status", ""), packet.get("explanation", ""))
        ),
        *(_text(markup) for p in packets["metrics"].values() for markup in _rendered_fragments(p)),
    ]
    for text in visible:
        assert not re.search(r"\b[0-9a-f]{32,}\b|[+-]\d\d:\d\d\b", text), text
        assert not any(identifier in text for identifier in identifiers), text
    assert f"{scope.cutoff:%Y-%m-%d %H:%M} UTC" in packets["scope"]
    # The identifiers move to the reproduction settings rather than disappearing.
    provenance = _text(_interaction_packets(_scan, whole=True)["provenance"])
    assert all(identifier in provenance for identifier in identifiers), provenance
