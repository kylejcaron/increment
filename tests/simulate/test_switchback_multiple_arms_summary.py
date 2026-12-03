"""Contract tests for the committed switchback multiple-arms summary and admission table.

Every published verdict is recomputed here from the integer counts stored in the summary
JSON, and compared with the committed values and with the protocol's pinned figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from calibration.switchback_multiple_arms_summary import (
    admission,
    admission_markdown,
    anchor_pass,
    design_cells,
    error_table,
)

PROTOCOLS = Path(__file__).resolve().parents[2] / "calibration" / "protocols"
SUMMARY = PROTOCOLS / "switchback_multiple_arms.summary.json"
ADMISSION = PROTOCOLS / "switchback_multiple_arms.admission.md"


@pytest.fixture(scope="module")
def summary():
    return json.loads(SUMMARY.read_text())


def test_design_cell_verdicts_recompute_from_counts(summary):
    assert design_cells(summary["records"]) == summary["design_cells"]
    assert len(summary["design_cells"]) == 180


def test_record_counts_are_integers_within_the_draw_count(summary):
    assert len(summary["records"]) == 1080
    for record in summary["records"]:
        assert set(record["unavailable"].values()) == {0}
        assert len(record["counts"]) == 12
        for triple in record["counts"]:
            assert len(triple) == 3
            assert all(isinstance(k, int) and 0 <= k <= record["reps"] for k in triple)


@pytest.mark.parametrize(
    ("key", "familywise", "type_one", "partial_grid", "anchor_familywise", "grid", "anchor"),
    [
        ("0.01", 0.0218, 0.0122, 0.0218, 0.0211, 155, 17),
        ("0.05", 0.0996, 0.0545, 0.0644, 0.0979, 154, 18),
        ("0.10", 0.1910, 0.1069, 0.1186, 0.1862, 152, 17),
    ],
)
def test_error_table_rows_match_the_protocol(
    summary, key, familywise, type_one, partial_grid, anchor_familywise, grid, anchor
):
    row = next(
        r for r in error_table(summary["records"], summary["design_cells"]) if r["level"] == key
    )
    assert row["null_grid_max_familywise"] == pytest.approx(familywise, abs=5e-5)
    assert row["null_grid_max_type_one"] == pytest.approx(type_one, abs=5e-5)
    assert row["partial_null_grid_max"] == pytest.approx(partial_grid, abs=5e-5)
    assert row["null_anchor_max_familywise"] == pytest.approx(anchor_familywise, abs=5e-5)
    assert row["grid_cells_passing"] == grid
    assert row["anchor_cells_passing"] == anchor


def test_admission_counts_match_the_protocol(summary):
    result = admission(summary["design_cells"])
    assert len(result.frontier) == 216
    assert result.admitted == 1689
    assert result.failed == 89
    assert len(result.not_closed) == 166
    assert result.admitted + len(result.not_closed) + result.failed == 1944


EXPECTED_UNBOUNDED = [
    ("K4_A2_B1_C1", "shared_block", "greater", "0.10"),
    ("K4_A2_B1_C1", "unit_cycle", "greater", "0.10/6"),
    ("K4_A2_B1_C1", "unit_cycle", "less", "0.01/2"),
    ("K4_A2_B1_C1", "unit_cycle", "less", "0.05/2"),
    ("K4_A2_B1_C1", "unit_cycle", "less", "0.05/6"),
    ("K4_A2_B1_C1", "unit_cycle", "less", "0.10/4"),
    ("K6_A2_B2_C2", "shared_block", "less", "0.01"),
    ("K6_A2_B2_C2", "shared_block", "less", "0.05/6"),
]


def test_anchor_failed_admitted_groups_are_the_protocol_list(summary):
    result = admission(summary["design_cells"])
    anchors = anchor_pass(summary["design_cells"])
    unbounded = sorted(group for group in result.frontier if not anchors[group])
    assert unbounded == sorted(EXPECTED_UNBOUNDED)


def test_committed_admission_table_is_the_rendered_one(summary):
    rendered = admission_markdown(
        admission(summary["design_cells"]), anchor_pass(summary["design_cells"])
    )
    assert ADMISSION.read_text() == rendered
