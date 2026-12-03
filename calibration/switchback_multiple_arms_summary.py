"""Tabulate the committed summary of the switchback multiple-arms calibration.

Reads the raw ``records.jsonl`` written by ``calibration.switchback_multiple_arms`` and
writes two committed files: the summary JSON, which holds every record's integer
rejection counts and each design cell's verdicts, and the admission markdown. Every
published rate, pass verdict and admission row is recomputed from the counts by the
functions below; nothing is read from the raw simulation output except through them.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from calibration.switchback_multiple_arms import (
    ANCHOR_UNITS,
    CARRYOVERS,
    CONFIDENCE,
    CYCLES,
    LEVEL_KEYS,
    RHOS,
    UNITS,
    clopper_pearson,
    level_for,
)

ARMS = ("B", "C")
SHARED_BLOCK_UNIT_CAP = 40
Group = tuple[str, str, str, str]
COUNT_ORDER = (
    "counts[i][j] is [k_B, k_C, k_familywise] for LEVEL_KEYS[j] of record i: the counted "
    "rejections of comparisons B and C, and of the familywise rule; n is the record's reps. "
    "For a null arm, a counted rejection is a type-I error; for a non-null arm it is a "
    "sign-aware power rejection in alternative records. null lists the arms whose effect is "
    "zero. Each design cell's levels maps a level key to [pass, max_rule_ci99_lo]. Each design "
    "cell's refused maps each record id with an unavailable draw to its unavailable counts; a "
    "cell with any refused record passes at no level."
)


def _lower(count: int, reps: int) -> float:
    return clopper_pearson(count, reps, CONFIDENCE)[0]


def summarize_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """The committed form of one raw record: identifiers, draw count and integer counts."""
    counts = []
    for key in LEVEL_KEYS:
        entry = record[key]
        by_arm = {
            **entry.get("type_one_by_comparison", {}),
            **entry.get("partial_null_by_comparison", {}),
            **entry.get("power_by_comparison", {}),
        }
        counts.append([by_arm[arm]["k"] for arm in ARMS] + [entry["familywise"]["k"]])
    return {
        "cell": record["cell"],
        "null": "".join(arm for arm in ARMS if record["effects"][arm] == 0.0),
        "seed": record["seed"],
        "reps": record["reps"],
        "chunk": record["chunk"],
        "unavailable": record["unavailable"],
        "bias_b_vs_a": round(record["bias_b_vs_a"], 6),
        "wall_seconds": round(record["wall_seconds"], 1),
        "counts": counts,
    }


def _design(cell: str) -> tuple[str, int, int, str, str]:
    """(schedule, units, cycles, grain, alternative) from a cell id."""
    _kind, schedule, units, cycles, grain, alternative, _rho, _carry = cell.split("/")
    return schedule, int(units[1:]), int(cycles[1:]), grain, alternative


def _rule_lower(record: Mapping[str, Any], j: int) -> float:
    """Largest 99% lower bound over the null arms of ``record`` at level key ``j``."""
    reps = record["reps"]
    return max(
        (_lower(record["counts"][j][ARMS.index(arm)], reps) for arm in record["null"]),
        default=0.0,
    )


def _identity(cell: str) -> tuple[str, float, float]:
    """(kind, rho, carryover) from a cell id."""
    kind, _schedule, _units, _cycles, _grain, _alternative, rho, carryover = cell.split("/")
    return kind, float(rho[3:]), float(carryover[5:])


_EXPECTED = {("null", rho, 0.0) for rho in RHOS} | {
    ("alternative", rho, carryover) for rho in RHOS for carryover in CARRYOVERS
}


def design_cells(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per design cell and level key: [pass, largest rule lower bound].

    A design cell passes at a level when each of its six records has, for each null arm,
    a 99% lower bound at most the level. This is the rule that ``passes`` applies, with the
    same guards: one null and one alternative record per rho and carryover. A cell with an
    unavailable draw is refused: it passes at no level, and ``refused`` lists each record's
    unavailable counts. A cell with a missing record raises ValueError.
    """
    grouped: dict[tuple[str, int, int, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[_design(record["cell"])].append(record)
    cells = []
    for (schedule, units, cycles, grain, alternative), members in grouped.items():
        found = {_identity(record["cell"]) for record in members}
        if found != _EXPECTED or len(found) != len(members):
            raise ValueError(
                "a design cell needs one null and one alternative record per rho and carryover"
            )
        refused = {
            record["cell"]: record["unavailable"]
            for record in members
            if any(record["unavailable"].values())
        }
        levels = {}
        for j, key in enumerate(LEVEL_KEYS):
            worst = max(_rule_lower(record, j) for record in members)
            levels[key] = [not refused and worst <= level_for(key), round(worst, 6)]
        cells.append(
            {
                "schedule": schedule,
                "units": units,
                "cycles": cycles,
                "grain": grain,
                "alternative": alternative,
                "levels": levels,
                "refused": refused,
            }
        )
    return cells


def _rate(record: Mapping[str, Any], j: int, slot: int) -> float:
    return record["counts"][j][slot] / record["reps"]


def _is_null(record: Mapping[str, Any]) -> bool:
    return record["cell"].startswith("null/")


def error_table(
    records: Sequence[Mapping[str, Any]], cells: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Rows of the protocol's error table, one per level key, recomputed from counts."""
    grid = [r for r in records if _design(r["cell"])[1] in UNITS]
    anchor = [r for r in records if _design(r["cell"])[1] == ANCHOR_UNITS]
    unavailable = [r["cell"] for r in grid + anchor if any(r["unavailable"].values())]
    if unavailable:
        names = ", ".join(unavailable[:3])
        raise ValueError(f"error_table cannot publish maxima over unavailable draws: {names}")
    null_grid = [r for r in grid if _is_null(r)]
    alt_grid = [r for r in grid if not _is_null(r)]
    null_anchor = [r for r in anchor if _is_null(r)]
    alt_anchor = [r for r in anchor if not _is_null(r)]
    grid_cells = [c for c in cells if c["units"] in UNITS]
    anchor_cells = [c for c in cells if c["units"] == ANCHOR_UNITS]
    rows = []
    for j, key in enumerate(LEVEL_KEYS):
        rows.append(
            {
                "level": key,
                "null_grid_max_familywise": max(_rate(r, j, 2) for r in null_grid),
                "null_grid_max_type_one": max(
                    _rate(r, j, ARMS.index(arm)) for r in null_grid for arm in ARMS
                ),
                "null_grid_max_type_one_ci99_lo": max(
                    _lower(r["counts"][j][ARMS.index(arm)], r["reps"])
                    for r in null_grid
                    for arm in ARMS
                ),
                "partial_null_grid_max": max(
                    _rate(r, j, ARMS.index(arm)) for r in alt_grid for arm in r["null"]
                ),
                "partial_null_grid_max_ci99_lo": max(
                    _lower(r["counts"][j][ARMS.index(arm)], r["reps"])
                    for r in alt_grid
                    for arm in r["null"]
                ),
                "null_anchor_max_familywise": max(_rate(r, j, 2) for r in null_anchor),
                "null_anchor_max_type_one": max(
                    _rate(r, j, ARMS.index(arm)) for r in null_anchor for arm in ARMS
                ),
                "partial_null_anchor_max": max(
                    _rate(r, j, ARMS.index(arm)) for r in alt_anchor for arm in r["null"]
                ),
                "grid_cells_passing": sum(c["levels"][key][0] for c in grid_cells),
                "anchor_cells_passing": sum(c["levels"][key][0] for c in anchor_cells),
            }
        )
    return rows


@dataclass(frozen=True)
class Admission:
    """Admission outcome over the grid.

    ``frontier`` maps each group to its minimal admitted (units, cycles) cells.
    ``not_closed`` lists (group, (units, cycles), bound) for passing cells that are not
    admitted. ``admitted`` and ``failed`` count grid rows.
    """

    frontier: dict[Group, list[tuple[int, int]]]
    not_closed: list[tuple[Group, tuple[int, int], float]]
    admitted: int
    failed: int


def admission(cells: Sequence[Mapping[str, Any]]) -> Admission:
    """Admitted rows for each (schedule, grain, alternative, level key) group.

    A grid cell is admitted when it passes and every grid cell with at least its units
    and at least its cycles, in the same group, also passes. Rows: 3 schedules × 2 grains
    × 3 alternatives × 12 level keys × 9 grid cells.
    """
    groups: dict[Group, dict[tuple[int, int], Any]] = {}
    for cell in cells:
        if cell["units"] not in UNITS:
            continue
        for key in LEVEL_KEYS:
            group = (cell["schedule"], cell["grain"], cell["alternative"], key)
            groups.setdefault(group, {})[(cell["units"], cell["cycles"])] = cell["levels"][key]
    frontier: dict[Group, list[tuple[int, int]]] = {}
    not_closed: list[tuple[Group, tuple[int, int], float]] = []
    admitted_count = 0
    failed_count = 0
    for group, by_size in groups.items():
        if len(by_size) != len(UNITS) * len(CYCLES):
            raise ValueError("an admission group needs every grid cell (units x cycles)")
        admitted: set[tuple[int, int]] = set()
        for (units, cycles), (passed, bound) in by_size.items():
            if not passed:
                failed_count += 1
                continue
            closed = all(by_size[(u, c)][0] for (u, c) in by_size if u >= units and c >= cycles)
            if closed:
                admitted.add((units, cycles))
                admitted_count += 1
            else:
                not_closed.append((group, (units, cycles), bound))
        frontier[group] = sorted(
            size
            for size in admitted
            if not any(
                other != size and other[0] <= size[0] and other[1] <= size[1] for other in admitted
            )
        )
    return Admission(frontier, not_closed, admitted_count, failed_count)


def anchor_pass(cells: Sequence[Mapping[str, Any]]) -> dict[Group, bool]:
    """Whether the anchor cell passed, for every (schedule, grain, alternative, key) group."""
    return {
        (cell["schedule"], cell["grain"], cell["alternative"], key): cell["levels"][key][0]
        for cell in cells
        if cell["units"] == ANCHOR_UNITS
        for key in LEVEL_KEYS
    }


def admission_markdown(result: Admission, anchors: Mapping[Group, bool]) -> str:
    lines = [
        "# Switchback multiple arms: admission table",
        "",
        "Generated from `switchback_multiple_arms.summary.json` by "
        "`calibration/switchback_multiple_arms_summary.py`. The definitions are in "
        "`switchback_multiple_arms.md` (Admission and gate).",
        "",
        f"## Admitted frontier ({len(result.frontier)} groups)",
        "",
        "Each group is (schedule, grain, alternative, level key). The frontier is the set "
        "of minimal admitted (units, cycles) cells. `Unbounded` is whether the group's "
        "anchor cell (60 units, 112 cycles) passed. A shared_block group whose anchor passed "
        "reads `yes, units ≤ 40`: its units stop at the Milestone 2 cap.",
        "",
        "| Schedule | Grain | Alternative | Level key | Frontier (units, cycles) | Unbounded |",
        "|---|---|---|---|---|---|",
    ]
    for group, sizes in result.frontier.items():
        schedule, grain, alternative, key = group
        shown = "; ".join(f"({u}, {c})" for u, c in sizes)
        if not anchors[group]:
            unbounded = "no"
        elif grain == "shared_block":
            unbounded = f"yes, units ≤ {SHARED_BLOCK_UNIT_CAP}"
        else:
            unbounded = "yes"
        lines.append(f"| {schedule} | {grain} | {alternative} | {key} | {shown} | {unbounded} |")
    lines += [
        "",
        f"## Passing but not upward-closed ({len(result.not_closed)} cells, not admitted)",
        "",
        "| Schedule | Grain | Alternative | Level key | Units | Cycles | Max rule CI99 lower |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for (schedule, grain, alternative, key), (units, cycles), bound in result.not_closed:
        lines.append(
            f"| {schedule} | {grain} | {alternative} | {key} | {units} | {cycles} | {bound:.6f} |"
        )
    return "\n".join(lines) + "\n"


def _dump(summary: Mapping[str, Any]) -> str:
    """One record or design cell per line, so the committed file diffs cleanly."""
    parts = []
    for key, value in summary.items():
        if isinstance(value, list):
            body = ",\n".join("    " + json.dumps(item, separators=(",", ":")) for item in value)
            parts.append(f'  "{key}": [\n{body}\n  ]')
        else:
            parts.append(f'  "{key}": {json.dumps(value, separators=(",", ":"))}')
    return "{\n" + ",\n".join(parts) + "\n}\n"


def build(records_path: Path) -> dict[str, Any]:
    with records_path.open() as handle:
        raw = [json.loads(line) for line in handle]
    summarized = [summarize_record(record) for record in raw]
    return {
        "level_keys": list(LEVEL_KEYS),
        "count_order": COUNT_ORDER,
        "records": summarized,
        "design_cells": design_cells(summarized),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", required=True, type=Path, help="records.jsonl to read")
    parser.add_argument("--summary", required=True, type=Path, help="summary JSON to write")
    parser.add_argument("--admission", required=True, type=Path, help="markdown to write")
    args = parser.parse_args(argv)
    summary = build(args.records)
    args.summary.write_text(_dump(summary))
    result = admission(summary["design_cells"])
    args.admission.write_text(admission_markdown(result, anchor_pass(summary["design_cells"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
