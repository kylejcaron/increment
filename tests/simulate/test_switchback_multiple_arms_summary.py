"""Contract tests for the committed switchback multiple-arms summary and admission table.

Every published verdict is recomputed here from the integer counts stored in the summary
JSON, and compared with the committed values and with the protocol's pinned figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from calibration.switchback_multiple_arms import (
    CARRYOVERS,
    CONFIDENCE,
    CYCLES,
    LEVEL_KEYS,
    RHOS,
    UNITS,
    clopper_pearson,
    level_for,
    passes,
)
from calibration.switchback_multiple_arms_summary import (
    admission,
    admission_markdown,
    anchor_pass,
    design_cells,
    error_table,
    summarize_record,
)

PROTOCOLS = Path(__file__).resolve().parents[2] / "calibration" / "protocols"
SUMMARY = PROTOCOLS / "switchback_multiple_arms.summary.json"
ADMISSION = PROTOCOLS / "switchback_multiple_arms.admission.md"
PROTOCOL = PROTOCOLS / "switchback_multiple_arms.md"


@pytest.fixture(scope="module")
def summary():
    return json.loads(SUMMARY.read_text())


@pytest.fixture(scope="module")
def error_rows(summary):
    return error_table(summary["records"], summary["design_cells"])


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


# The protocol's error table, one row per level key. Rates are k/20,000, so four decimals
# hit exact ties; the slack covers float ties.
ROUNDING = 5e-5 + 1e-9

ERROR_ROWS = [
    ("0.01", 0.0218, 0.0122, 0.0103, 0.0218, 0.0168, 0.0211, 0.0117, 0.0144, 155, 17),
    ("0.01/2", 0.0117, 0.0065, 0.0051, 0.0142, 0.0103, 0.0115, 0.0065, 0.0076, 155, 17),
    ("0.01/4", 0.0062, 0.0037, 0.0026, 0.0092, 0.0061, 0.0062, 0.0032, 0.0044, 152, 18),
    ("0.01/6", 0.0046, 0.0026, 0.0018, 0.0076, 0.0048, 0.0042, 0.0023, 0.0034, 157, 18),
    ("0.05", 0.0996, 0.0545, 0.0504, 0.0644, 0.0558, 0.0979, 0.0530, 0.0572, 154, 18),
    ("0.05/2", 0.0511, 0.0281, 0.0252, 0.0388, 0.0321, 0.0509, 0.0281, 0.0294, 153, 17),
    ("0.05/4", 0.0267, 0.0147, 0.0126, 0.0238, 0.0186, 0.0262, 0.0145, 0.0168, 157, 18),
    ("0.05/6", 0.0187, 0.0103, 0.0086, 0.0184, 0.0139, 0.0181, 0.0103, 0.0128, 156, 16),
    ("0.10", 0.1910, 0.1069, 0.1013, 0.1186, 0.1071, 0.1862, 0.1051, 0.1118, 152, 17),
    ("0.10/2", 0.0996, 0.0545, 0.0504, 0.0644, 0.0558, 0.0979, 0.0530, 0.0572, 154, 18),
    ("0.10/4", 0.0511, 0.0281, 0.0252, 0.0388, 0.0321, 0.0509, 0.0281, 0.0294, 153, 17),
    ("0.10/6", 0.0355, 0.0191, 0.0166, 0.0278, 0.0222, 0.0349, 0.0194, 0.0206, 157, 17),
]


@pytest.mark.parametrize(
    (
        "key",
        "familywise",
        "type_one",
        "type_one_lo",
        "partial_grid",
        "partial_grid_lo",
        "anchor_familywise",
        "anchor_type_one",
        "anchor_partial",
        "grid",
        "anchor",
    ),
    ERROR_ROWS,
)
def test_error_table_rows_match_the_protocol(
    error_rows,
    key,
    familywise,
    type_one,
    type_one_lo,
    partial_grid,
    partial_grid_lo,
    anchor_familywise,
    anchor_type_one,
    anchor_partial,
    grid,
    anchor,
):
    row = next(r for r in error_rows if r["level"] == key)
    assert row["null_grid_max_familywise"] == pytest.approx(familywise, abs=ROUNDING)
    assert row["null_grid_max_type_one"] == pytest.approx(type_one, abs=ROUNDING)
    assert row["null_grid_max_type_one_ci99_lo"] == pytest.approx(type_one_lo, abs=ROUNDING)
    assert row["partial_null_grid_max"] == pytest.approx(partial_grid, abs=ROUNDING)
    assert row["partial_null_grid_max_ci99_lo"] == pytest.approx(partial_grid_lo, abs=ROUNDING)
    assert row["null_anchor_max_familywise"] == pytest.approx(anchor_familywise, abs=ROUNDING)
    assert row["null_anchor_max_type_one"] == pytest.approx(anchor_type_one, abs=ROUNDING)
    assert row["partial_null_anchor_max"] == pytest.approx(anchor_partial, abs=ROUNDING)
    assert row["grid_cells_passing"] == grid
    assert row["anchor_cells_passing"] == anchor


def test_grid_pass_counts_match_the_protocol(summary):
    passed: dict[tuple[str, str, str], list[int]] = {}
    for cell in summary["design_cells"]:
        if cell["units"] in UNITS and cell["cycles"] in CYCLES:
            group = (cell["schedule"], cell["grain"], cell["alternative"])
            row = passed.setdefault(group, [0] * len(LEVEL_KEYS))
            for j, key in enumerate(LEVEL_KEYS):
                row[j] += cell["levels"][key][0]
    section = PROTOCOL.read_text().split("Grid pass counts")[1].split("Anchor verdicts")[0]
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in section.splitlines()
        if line.startswith("| K")
    ]
    assert len(rows) == 18
    for schedule, grain, alternative, *counts in rows:
        assert [int(count) for count in counts] == passed[(schedule, grain, alternative)]


def _block(k, reps):
    return {"k": k, "n": reps, "rate": k / reps, "ci99": list(clopper_pearson(k, reps, CONFIDENCE))}


def _raw_record(kind, rho, carryover, *, type_one_k, partial_k, unavailable):
    reps = 20_000
    effects = {"B": 0.0, "C": 0.0} if kind == "null" else {"B": 2.0, "C": 0.0}
    record = {
        "cell": f"{kind}/K3_A1_B1_C1/U4/C14/unit_cycle/two-sided/rho{rho}/carry{carryover}",
        "kind": kind,
        "rho": rho,
        "carryover": carryover,
        "schedule": "K3_A1_B1_C1",
        "units": 4,
        "cycles": 14,
        "grain": "unit_cycle",
        "alternative": "two-sided",
        "effects": effects,
        "seed": 1,
        "reps": reps,
        "chunk": 1,
        "unavailable": unavailable,
        "bias_b_vs_a": 0.0,
        "wall_seconds": 0.0,
    }
    for key in LEVEL_KEYS:
        familywise = _block(0, reps)
        if kind == "null":
            arms = {
                "type_one_by_comparison": {
                    "B": _block(type_one_k, reps),
                    "C": _block(type_one_k, reps),
                }
            }
        else:
            arms = {
                "partial_null_by_comparison": {"C": _block(partial_k, reps)},
                "power_by_comparison": {"B": _block(0, reps)},
            }
        record[key] = {"level": level_for(key), "familywise": familywise, **arms}
    return record


def _raw_cell(*, type_one_k=0, partial_k=0, unavailable=None):
    """A complete raw design cell: one null and one alternative record per rho and carryover."""
    unavailable = {"B": 0, "C": 0} if unavailable is None else unavailable
    kwargs = {"type_one_k": type_one_k, "partial_k": partial_k, "unavailable": unavailable}
    records = [_raw_record("null", rho, 0.0, **kwargs) for rho in RHOS]
    records += [
        _raw_record("alternative", rho, carryover, **kwargs)
        for rho in RHOS
        for carryover in CARRYOVERS
    ]
    return records


def _verdicts(records):
    cells = design_cells([summarize_record(record) for record in records])
    assert len(cells) == 1
    return {key: cells[0]["levels"][key][0] for key in LEVEL_KEYS}


def test_summarize_record_reads_each_slot():
    record = _raw_record("null", 0.0, 0.0, type_one_k=0, partial_k=0, unavailable={"B": 0, "C": 0})
    for j, key in enumerate(LEVEL_KEYS):
        record[key]["type_one_by_comparison"] = {
            "B": _block(100 + j, 20_000),
            "C": _block(200 + j, 20_000),
        }
        record[key]["familywise"] = _block(300 + j, 20_000)
    counts = summarize_record(record)["counts"]
    assert counts == [[100 + j, 200 + j, 300 + j] for j in range(len(LEVEL_KEYS))]


@pytest.mark.parametrize(("type_one_k", "partial_k"), [(0, 0), (1500, 0), (0, 1500), (1500, 1500)])
def test_design_cell_verdicts_match_passes(type_one_k, partial_k):
    records = _raw_cell(type_one_k=type_one_k, partial_k=partial_k)
    verdicts = _verdicts(records)
    assert verdicts == {key: passes(records, alpha=key) for key in LEVEL_KEYS}
    if type_one_k or partial_k:
        assert set(verdicts.values()) == {True, False}


def test_design_cell_refuses_an_unavailable_draw():
    records = _raw_cell(unavailable={"B": 1, "C": 0})
    with pytest.raises(ValueError):
        passes(records, alpha="0.05")
    cells = design_cells([summarize_record(record) for record in records])
    assert not any(passed for passed, _ in cells[0]["levels"].values())
    assert set(cells[0]["refused"]) == {record["cell"] for record in records}


def test_error_table_refuses_an_unavailable_draw(summary):
    records = [{**record, "unavailable": {"B": 1, "C": 0}} for record in summary["records"]]
    with pytest.raises(ValueError):
        error_table(records, summary["design_cells"])


def test_design_cell_needs_every_record():
    records = _raw_cell()[:-1]
    with pytest.raises(ValueError):
        design_cells([summarize_record(record) for record in records])


def test_admission_needs_every_grid_cell(summary):
    cells = [
        c
        for c in summary["design_cells"]
        if not (
            c["schedule"] == "K3_A1_B1_C1"
            and c["units"] == 4
            and c["cycles"] == 14
            and c["grain"] == "unit_cycle"
            and c["alternative"] == "two-sided"
        )
    ]
    with pytest.raises(ValueError):
        admission(cells)


def test_admission_counts_match_the_protocol(summary):
    result = admission(summary["design_cells"])
    assert len(result.frontier) == 216
    assert result.admitted == 1689
    assert result.failed == 89
    assert len(result.not_closed) == 166
    assert result.admitted + len(result.not_closed) + result.failed == 1944


def test_group_without_admitted_cell_has_no_frontier_row(summary):
    group = ("K4_A2_B1_C1", "unit_cycle", "less", "0.01/2")
    assert group in admission(summary["design_cells"]).frontier
    cells = []
    for cell in summary["design_cells"]:
        if (cell["schedule"], cell["grain"], cell["alternative"]) == group[:3]:
            levels = {**cell["levels"], group[3]: [False, *cell["levels"][group[3]][1:]]}
            cell = {**cell, "levels": levels}
        cells.append(cell)
    result = admission(cells)
    assert group not in result.frontier
    assert len(result.frontier) == 215


EXPECTED_ANCHOR_FAILED = [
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
    anchor_failed = sorted(group for group in result.frontier if not anchors[group])
    assert anchor_failed == sorted(EXPECTED_ANCHOR_FAILED)


def test_committed_admission_table_is_the_rendered_one(summary):
    rendered = admission_markdown(
        admission(summary["design_cells"]), anchor_pass(summary["design_cells"])
    )
    assert ADMISSION.read_text() == rendered


def test_shared_block_frontier_rows_carry_the_unit_cap():
    frontier = ADMISSION.read_text().split("## Passing")[0]
    rows = [line for line in frontier.splitlines() if "| shared_block |" in line]
    assert rows
    assert all(line.endswith(("| yes, units ≤ 40 |", "| no |")) for line in rows)
    assert any(line.endswith("| yes, units ≤ 40 |") for line in rows)
