"""Summarise and grade the several-arm switchback calibration.

Reads the raw ``records.jsonl`` files written by ``calibration.switchback_multiple_arms`` for one
metric kind and writes the committed files: a summary per kind of schedule, which holds every
record's integer counts and each design cell's verdicts, and a readable results page. Every
published rate and verdict is recomputed from the counts by the functions below:

    uv run python -m calibration.switchback_multiple_arms_summary --records RECORDS \
        --confirmation CONFIRMATION_RECORDS --stem STEM
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any, Literal, NamedTuple

from calibration.switchback_multiple_arms import (
    CELL_ID_PREFIX,
    CONFIDENCE,
    CONFIRMATION_PREFIX,
    JUDGED_CARRYOVERS,
    PERCENT_TALLIES,
    SHARED_LIFT_PREFIX,
    WINDOW_GRAIN,
    DesignIdentity,
    clopper_pearson,
    expected_sets,
    level_for,
    level_keys,
    original_prefix,
)

type Verdict = Literal["ok", "note", "refuse", "unsound"]
_PASSING_VERDICTS = ("ok", "note")
# A design cell and level key whose largest judged 99% lower bound exceeds CANDIDATE_FACTOR times
# the level is a candidate, graded from its confirmation records alone; above REFUSAL_FACTOR times
# the level it is refused.
CANDIDATE_FACTOR = 1.2
REFUSAL_FACTOR = 2.0
# The cap on Monte Carlo draws with no answer: a ratio's weak denominator, or no unit with two
# windows of each arm.
NO_ANSWER_THRESHOLD = 0.10
COUNT_ORDER = (
    "counts[i][j] is [k_arm1, ..., k_armJ, k_familywise] for level_keys(J)[j] of record i: "
    "the counted rejections of each treatment-vs-control comparison (in record arm order) and "
    "of the familywise rule; n is the record's reps. For a null arm, a counted rejection is a "
    "type-I error; for a non-null arm it is a sign-aware power rejection in alternative "
    "records. null lists the arms whose effect is zero. Each design cell's levels maps a "
    "level key to [pass, max_rule_ci99_lo]. Each design cell's refused maps each record id "
    "with an unavailable draw to its unavailable counts; a cell with any refused record passes "
    "at no level. A ratio record's weak_denominator[j] lists each arm's refused count at level "
    "key j (n is the record's reps). A percent-lift record's percent_lift[j] lists, per arm in "
    "record order, [theta, judged, tallies] with tallies in PERCENT_TALLIES order."
    " A null theta is judged per draw. A version 3 design cell's verdicts maps a "
    "level key to [verdict, largest judged rate, no-answer rate], the no-answer rate set only on a "
    "cell refused because a comparison too often gave no answer, and verdict unsound on a cell "
    "whose judged records cannot be graded (a draw without a standard error, or a percent-lift "
    "set disagreeing with the additive test); candidates lists the level keys "
    "graded from the cell's confirmation records (cell ids prefixed v3c/)."
)


@cache
def _lower(count: int, reps: int) -> float:
    return clopper_pearson(count, reps, CONFIDENCE)[0]


class _CellId(NamedTuple):
    """The parts of a cell id (``Cell.cell_id``)."""

    prefix: str
    kind: str
    schedule: str
    units: int
    cycles: int
    grain: str
    alternative: str
    rho: float
    carryover: float
    metric_kind: str

    @property
    def design(self) -> DesignIdentity:
        return (
            self.metric_kind,
            self.schedule,
            self.units,
            self.cycles,
            self.grain,
            self.alternative,
        )


@cache
def _parse_cell(cell: str) -> _CellId:
    parts = cell.split("/")
    prefix = f"{parts[0]}/"
    metric_kind = parts.pop().removeprefix("kind=") if parts[-1].startswith("kind=") else "total"
    if len(parts) != 9 or prefix not in (CELL_ID_PREFIX, SHARED_LIFT_PREFIX, CONFIRMATION_PREFIX):
        raise ValueError(f"unrecognized cell id format {cell!r}")
    _, kind, schedule, units, cycles, grain, alternative, rho, carryover = parts
    return _CellId(
        prefix,
        kind,
        schedule,
        int(units[1:]),
        int(cycles[1:]),
        grain,
        alternative,
        float(rho[3:]),
        float(carryover[5:]),
        metric_kind,
    )


def _is_confirmation(record: Mapping[str, Any]) -> bool:
    return _parse_cell(record["cell"]).prefix == CONFIRMATION_PREFIX


def _is_judged(record: Mapping[str, Any]) -> bool:
    return _parse_cell(record["cell"]).carryover in JUDGED_CARRYOVERS


def _arms(record: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(record["unavailable"])


def _level_sort_key(key: str) -> tuple[float, int]:
    alpha, _, split = key.partition("/")
    return float(alpha), int(split) if split else 1


def summarize_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """The committed form of one raw record: identifiers, draw count and integer counts.

    Ratio records also carry each level's refused counts, percent-lift records each level's
    theta, judged flag and tallies per arm, and window records their refused draws.
    """
    cell = _parse_cell(record["cell"])
    arms = tuple(arm for arm in record["effects"] if arm != "A")
    keys = level_keys(len(arms))
    counts = []
    for key in keys:
        entry = record[key]
        by_arm = {
            **entry.get("type_one_by_comparison", {}),
            **entry.get("partial_null_by_comparison", {}),
            **entry.get("power_by_comparison", {}),
        }
        counts.append([by_arm[arm]["k"] for arm in arms] + [entry["familywise"]["k"]])
    summarized: dict[str, Any] = {
        "cell": record["cell"],
        "null": "".join(arm for arm in arms if record["effects"][arm] == 0.0),
        "seed": record["seed"],
        "reps": record["reps"],
        "chunk": record["chunk"],
        "unavailable": {arm: record["unavailable"][arm] for arm in arms},
        "bias_b_vs_a": None if record["bias_b_vs_a"] is None else round(record["bias_b_vs_a"], 6),
        "wall_seconds": round(record["wall_seconds"], 1),
        "counts": counts,
    }
    if cell.metric_kind == "ratio":
        summarized["weak_denominator"] = [
            [record[key]["weak_denominator_by_comparison"][arm]["k"] for arm in arms]
            for key in keys
        ]
    if cell.metric_kind == "percent_lift":
        summarized["percent_lift"] = [
            [
                [
                    block["theta"],
                    block["judged"],
                    [block["counts"][name] for name in PERCENT_TALLIES],
                ]
                for block in (record[key]["percent_lift_by_comparison"][arm] for arm in arms)
            ]
            for key in keys
        ]
    if cell.metric_kind != "total":
        summarized["metric_kind"] = cell.metric_kind
    if cell.grain == WINDOW_GRAIN:
        summarized["window_refused"] = [
            record["window_refused_by_comparison"][arm]["k"] for arm in arms
        ]
        if "noncoverage_by_comparison" in record[keys[0]]:
            summarized["noncoverage"] = [
                record[key]["noncoverage_by_comparison"]["B"]["k"] for key in keys
            ]
    return summarized


def _null_counts(record: Mapping[str, Any], j: int) -> list[tuple[int, int]]:
    """Each null arm's (rejections, draws) in ``record`` at level key ``j``."""
    arms = _arms(record)
    return [(record["counts"][j][arms.index(arm)], record["reps"]) for arm in record["null"]]


def _coverage_misses(record: Mapping[str, Any], j: int) -> tuple[list[tuple[int, int]], bool]:
    """Each judged percent-lift coverage count as (misses, draws), and whether every set agrees.

    Misses over bounded draws are counted for every judged comparison with a bounded draw, and
    misses over all draws for B at zero carryover on alternative records. A set agrees when no
    draw contradicts the additive test.
    """
    cell = _parse_cell(record["cell"])
    counted: list[tuple[int, int]] = []
    agrees = True
    for arm, (_, judged, tallies) in zip(_arms(record), record["percent_lift"][j], strict=True):
        counts = dict(zip(PERCENT_TALLIES, tallies, strict=True))
        agrees = agrees and not counts["disagreements"]
        if not judged:
            continue
        if counts["bounded"]:
            counted.append((counts["noncover_bounded"], counts["bounded"]))
        if cell.kind == "alternative" and arm == "B" and cell.carryover == 0.0:
            counted.append((counts["noncover"], record["reps"]))
    return counted, agrees


@dataclass(frozen=True)
class _Judgment:
    """What a design cell's judged records show at one level key.

    ``lower`` and ``rate`` are the largest judged 99% lower bound and point rate: every null arm's
    rejection rate and, for percent lift, every judged coverage miss rate. ``sound`` is False when
    a judged draw had no standard error or a percent-lift set disagreed with the additive test.
    ``no_answer`` is the largest no-answer rate of a comparison, pooled over the records, and
    ``answered`` is whether every comparison's 99% lower bound on it is at most
    ``NO_ANSWER_THRESHOLD``.
    """

    lower: float
    rate: float
    sound: bool
    no_answer: float
    answered: bool


def _judge(design: DesignIdentity, records: Sequence[Mapping[str, Any]], j: int) -> _Judgment:
    """The judgment of a design cell's judged ``records`` at level key ``j``."""
    metric_kind, grain = design[0], design[4]
    counted = [pair for record in records for pair in _null_counts(record, j)]
    sound = not any(count for record in records for count in record["unavailable"].values())
    if metric_kind == "percent_lift":
        for record in records:
            misses, agrees = _coverage_misses(record, j)
            counted += misses
            sound = sound and agrees
    refused = [0] * len(_arms(records[0]))
    for record in records:
        if metric_kind == "ratio":
            refused = [a + b for a, b in zip(refused, record["weak_denominator"][j], strict=True)]
        if grain == WINDOW_GRAIN:
            refused = [a + b for a, b in zip(refused, record["window_refused"], strict=True)]
    draws = sum(record["reps"] for record in records)
    return _Judgment(
        lower=max(_lower(k, n) for k, n in counted),
        rate=max(k / n for k, n in counted),
        sound=sound,
        no_answer=max(refused) / draws,
        answered=_lower(max(refused), draws) <= NO_ANSWER_THRESHOLD,
    )


def _verdict(judgment: _Judgment, level: float) -> list[Any]:
    """[verdict, largest judged rate, no-answer rate] at one level.

    ``unsound`` when the records cannot be graded; otherwise ``refuse`` when the largest judged
    99% lower bound is above ``REFUSAL_FACTOR`` times the level or a comparison too often gave no
    answer, ``note`` when the bound is above ``CANDIDATE_FACTOR`` times the level, and ``ok``
    below that. The no-answer rate is set only on a cell refused for it.
    """
    verdict: Verdict = "ok"
    no_answer = None
    if not judgment.sound:
        verdict = "unsound"
    elif judgment.lower > REFUSAL_FACTOR * level:
        verdict = "refuse"
    elif not judgment.answered:
        verdict = "refuse"
        no_answer = round(judgment.no_answer, 6)
    elif judgment.lower > CANDIDATE_FACTOR * level:
        verdict = "note"
    return [verdict, round(judgment.rate, 6), no_answer]


def _record_sets(records: Sequence[Mapping[str, Any]]) -> set[tuple[str, float, float]]:
    cells = [_parse_cell(record["cell"]) for record in records]
    found = {(cell.kind, cell.rho, cell.carryover) for cell in cells}
    if len(found) != len(records):
        raise ValueError("a design cell needs one record per (kind, rho, carryover) it runs")
    return found


def _by_design(
    records: Sequence[Mapping[str, Any]],
) -> dict[DesignIdentity, list[Mapping[str, Any]]]:
    grouped: dict[DesignIdentity, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[_parse_cell(record["cell"]).design].append(record)
    return grouped


def _judged_parts(
    design: DesignIdentity, members: Sequence[Mapping[str, Any]]
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """A design cell's judged original records and its confirmation records, each set complete."""
    metric_kind, _, units, cycles, grain, _ = design
    originals = [record for record in members if not _is_confirmation(record)]
    confirmations = [record for record in members if _is_confirmation(record)]
    expected = expected_sets(units, cycles)
    prefixes = {_parse_cell(record["cell"]).prefix for record in originals}
    if _record_sets(originals) != expected or prefixes != {original_prefix(metric_kind, grain)}:
        raise ValueError(f"{design} needs one record per (kind, rho, carryover) it runs")
    judged_sets = {item for item in expected if item[2] in JUDGED_CARRYOVERS}
    if confirmations and _record_sets(confirmations) != judged_sets:
        raise ValueError(f"confirmation records of {design} need one per judged record")
    return [record for record in originals if _is_judged(record)], confirmations


def _candidates(judgments: Sequence[_Judgment], keys: Sequence[str]) -> list[str]:
    """The level keys whose largest judged bound exceeds ``CANDIDATE_FACTOR`` times the level."""
    return [
        name
        for name, judgment in zip(keys, judgments, strict=True)
        if judgment.lower > CANDIDATE_FACTOR * level_for(name)
    ]


def design_cells(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each design cell's verdict per level key, with its largest judged lower bound and rate.

    A level key whose original records' largest judged bound exceeds ``CANDIDATE_FACTOR`` times
    the level is listed in ``candidates``; its rates and bounds come from the cell's confirmation
    records alone, but it stays ``unsound`` if its original records were. A candidate without
    confirmation records raises ValueError, as do confirmation records of a cell with no candidate
    and a cell with a missing record.
    """
    cells = []
    for design, members in _by_design(records).items():
        metric_kind, schedule, units, cycles, grain, alternative = design
        keys = level_keys(len(_arms(members[0])))
        judged, confirmations = _judged_parts(design, members)
        original = [_judge(design, judged, j) for j in range(len(keys))]
        candidates = _candidates(original, keys)
        if candidates and not confirmations:
            raise ValueError(
                f"{design} is a candidate at {', '.join(candidates)} and needs confirmation records"
            )
        if confirmations and not candidates:
            raise ValueError(
                f"{design} has confirmation records but is a candidate at no level key"
            )
        graded = {name: original[j] for j, name in enumerate(keys)}
        for j, name in enumerate(keys):
            if name in candidates:
                confirmed = _judge(design, confirmations, j)
                # New draws replace the rates, never the finding that the first draws are ungradable.
                graded[name] = replace(confirmed, sound=confirmed.sound and original[j].sound)
        verdicts = {name: _verdict(judgment, level_for(name)) for name, judgment in graded.items()}
        cells.append(
            {
                "schedule": schedule,
                "units": units,
                "cycles": cycles,
                "grain": grain,
                "alternative": alternative,
                "levels": {
                    name: [verdicts[name][0] in _PASSING_VERDICTS, round(judgment.lower, 6)]
                    for name, judgment in graded.items()
                },
                "refused": {
                    record["cell"]: record["unavailable"]
                    for record in (*judged, *confirmations)
                    if any(record["unavailable"].values())
                },
                **({} if metric_kind == "total" else {"metric_kind": metric_kind}),
                "protocol": "v3",
                "verdicts": verdicts,
                "candidates": candidates,
            }
        )
    return cells


def candidate_designs(records_paths: Sequence[Path]) -> list[DesignIdentity]:
    """Every design cell in ``records_paths`` with a candidate level key, in record order."""
    records = [summarize_record(record) for path in records_paths for record in _read(path)]
    if any(_is_confirmation(record) for record in records):
        raise ValueError("candidates are read from original records, not confirmation records")
    designs = []
    for design, members in _by_design(records).items():
        judged, _ = _judged_parts(design, members)
        keys = level_keys(len(_arms(members[0])))
        if _candidates([_judge(design, judged, j) for j in range(len(keys))], keys):
            designs.append(design)
    return designs


def false_positive_summary(summary: Mapping[str, Any], key: str) -> dict[str, float]:
    """One summary's false-positive rates at ``key``, and its margin over every level key.

    ``average`` and ``largest`` are over each null arm of each judged original record.
    ``margin`` is the largest graded 99% lower bound, as a multiple of its level.
    """
    rates = [
        k / n
        for record in summary["records"]
        if _is_judged(record) and not _is_confirmation(record)
        for k, n in _null_counts(record, level_keys(len(_arms(record))).index(key))
    ]
    return {
        "average": sum(rates) / len(rates),
        "largest": max(rates),
        "margin": max(
            bound / level_for(name)
            for cell in summary["design_cells"]
            for name, (_, bound) in cell["levels"].items()
        ),
    }


def power(summary: Mapping[str, Any], *, key: str, rho: float) -> dict[tuple[str, int, int], float]:
    """B's two-sided power per (schedule, units, cycles): effect 2, no carryover.

    Only rejections with the effect's sign count. Schedules not tested at ``key`` are left out.
    """
    found = {}
    for record in summary["records"]:
        cell = _parse_cell(record["cell"])
        arms = _arms(record)
        keys = level_keys(len(arms))
        if (
            (cell.kind, cell.alternative) == ("alternative", "two-sided")
            and (cell.rho, cell.carryover) == (rho, 0.0)
            and cell.prefix != CONFIRMATION_PREFIX
            and key in keys
        ):
            count = record["counts"][keys.index(key)][arms.index("B")]
            found[cell.schedule, cell.units, cell.cycles] = count / record["reps"]
    return found


def sensitivity_table(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Alternative records with carryover reaching retained windows, never judged.

    One row per level key: the largest partial-null rate, its 99% lower bound, and the largest
    absolute bias of B's contrast.
    """
    sensitivity = [record for record in records if not _is_judged(record)]
    if any(any(record["unavailable"].values()) for record in sensitivity):
        raise ValueError("a sensitivity record has a draw without a standard error")
    rows: dict[str, dict[str, Any]] = {}
    for record in sensitivity:
        for j, key in enumerate(level_keys(len(_arms(record)))):
            row = rows.setdefault(key, {"records": 0, "rate": 0.0, "lower": 0.0, "bias": 0.0})
            row["records"] += 1
            for k, n in _null_counts(record, j):
                row["rate"] = max(row["rate"], k / n)
                row["lower"] = max(row["lower"], _lower(k, n))
            row["bias"] = max(row["bias"], abs(record["bias_b_vs_a"]))
    return [{"level": key, **rows[key]} for key in sorted(rows, key=_level_sort_key)]


def _percent_check_rows(records: Sequence[Mapping[str, Any]]) -> Iterator[str]:
    """Rows for percent-lift disagreements and judged comparisons with no bounded draws."""
    for record in records:
        for j, key in enumerate(level_keys(len(_arms(record)))):
            for arm, (_, judged, tallies) in zip(
                _arms(record), record["percent_lift"][j], strict=True
            ):
                counts = dict(zip(PERCENT_TALLIES, tallies, strict=True))
                row = f"| {record['cell']} | {key} | {arm} |"
                if counts["disagreements"]:
                    yield f"{row} disagreements | {counts['disagreements']} |"
                if judged and not counts["bounded"]:
                    yield f"{row} no bounded draws | 0 |"


def _verdict_tables(cells: Sequence[Mapping[str, Any]], metric_kind: str) -> list[str]:
    """One table per verdict other than ``ok``, refusals split by cause, each with its own rate."""
    kind_header, kind_rule, kind_cell = (
        ("", "", "") if metric_kind == "total" else (" Metric kind |", "---|", f" {metric_kind} |")
    )
    tables = {
        "note": ("Noted: false-positive rate above 1.2 times the level", "Largest judged rate"),
        "error": ("Refused: false-positive rate above twice the level", "Largest judged rate"),
        "no_answer": ("Refused: no answer too often", "Largest no-answer rate"),
        "unsound": (
            "Refused: a judged draw had no standard error or a percent-lift set disagreed",
            "Largest judged rate",
        ),
    }
    rows: dict[str, list[str]] = {cause: [] for cause in tables}
    for cell in cells:
        for key, (verdict, rate, no_answer) in cell["verdicts"].items():
            if verdict == "ok":
                continue
            cause = verdict
            if verdict == "refuse":
                cause = "error" if no_answer is None else "no_answer"
            rows[cause].append(
                f"| {cell['schedule']} | {cell['grain']} | {cell['alternative']} |{kind_cell} {key} "
                f"| {cell['units']} | {cell['cycles']} "
                f"| {rate if no_answer is None else no_answer:.6f} |"
            )
    lines: list[str] = []
    for cause, (title, column) in tables.items():
        lines += [
            "",
            f"## {title} ({len(rows[cause])} cells)",
            "",
            f"| Schedule | Grain | Alternative |{kind_header} Level key | Units | Cycles | {column} |",
            f"|---|---|---|{kind_rule}---|---:|---:|---:|",
            *rows[cause],
        ]
    return lines


def results_markdown(
    records: Sequence[Mapping[str, Any]],
    cells: Sequence[Mapping[str, Any]],
    *,
    summary_names: Sequence[str],
) -> str:
    """The results page of one metric kind: every verdict other than ``ok``, and sensitivity."""
    metric_kind = _parse_cell(records[0]["cell"]).metric_kind
    sources = " and ".join(f"`{name}`" for name in summary_names)
    lines = [
        "# Switchback multiple arms: results",
        "",
        f"Generated from {sources} by "
        "`calibration/switchback_multiple_arms_summary.py`. The definitions are in "
        "`switchback_multiple_arms.md`.",
        *_verdict_tables(cells, metric_kind),
    ]
    percent_rows = list(_percent_check_rows(records)) if metric_kind == "percent_lift" else []
    if percent_rows:
        lines += [
            "",
            "## Percent-lift checks",
            "",
            "Each row is a comparison at one level key whose set disagrees with the additive test "
            "on some replicate, or that is judged with no bounded replicate to judge its coverage.",
            "",
            "| Cell | Level key | Comparison | Check | Count |",
            "|---|---|---|---|---:|",
            *percent_rows,
        ]
    lines += [
        "",
        "## Sensitivity: carryover reaching retained windows (not judged)",
        "",
        "Alternative records with carryover 0.5, run up to 40 units and 56 cycles. Bias is the "
        "mean error of B's contrast against its effect.",
        "",
        "| Metric kind | Level key | Records | Max partial-null rate | Max rate CI99 lower "
        "| Max absolute bias of B |",
        "|---|---|---:|---:|---:|---:|",
        *(
            f"| {metric_kind} | {row['level']} | {row['records']} | {row['rate']:.6f} "
            f"| {row['lower']:.6f} | {row['bias']:.6f} |"
            for row in sensitivity_table(records)
        ),
    ]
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


def _read(records_path: Path) -> list[dict[str, Any]]:
    with records_path.open() as handle:
        return [json.loads(line) for line in handle]


def _assemble(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "level_keys": sorted(
            {key for record in records for key in level_keys(len(_arms(record)))},
            key=_level_sort_key,
        ),
        "count_order": COUNT_ORDER,
        "records": records,
        "design_cells": design_cells(records),
    }


def write_outputs(records: Sequence[Mapping[str, Any]], stem: Path) -> list[Path]:
    """Write one metric kind's summarized ``records`` as summaries and results pages.

    Each grain's summary is ``<stem>.<grain>.summary.json.gz``. Fixed-count schedules share the
    page ``<stem>.results.md``; per-window coin flips have ``<stem>.window.results.md``.
    """
    kinds = {_parse_cell(record["cell"]).metric_kind for record in records}
    if len(kinds) != 1:
        raise ValueError(f"expected one metric kind, found {sorted(kinds)}")
    summaries: dict[str, dict[str, Any]] = {}
    written: list[Path] = []
    for grain in sorted({_parse_cell(record["cell"]).grain for record in records}):
        summaries[grain] = _assemble(
            [record for record in records if _parse_cell(record["cell"]).grain == grain]
        )
        path = stem.with_name(f"{stem.name}.{grain}.summary.json.gz")
        path.write_bytes(gzip.compress(_dump(summaries[grain]).encode("utf-8"), mtime=0))
        written.append(path)
    fixed = [grain for grain in summaries if grain != WINDOW_GRAIN]
    windows = [grain for grain in summaries if grain == WINDOW_GRAIN]
    for name, grains in ((stem.name, fixed), (f"{stem.name}.{WINDOW_GRAIN}", windows)):
        if not grains:
            continue
        page = stem.with_name(f"{name}.results.md")
        page.write_text(
            results_markdown(
                [record for grain in grains for record in summaries[grain]["records"]],
                [cell for grain in grains for cell in summaries[grain]["design_cells"]],
                summary_names=[f"{stem.name}.{grain}.summary.json.gz" for grain in grains],
            ),
            encoding="utf-8",
        )
        written.append(page)
    return written


def load_summary(path: Path) -> dict[str, Any]:
    """Read a committed summary."""
    return json.loads(gzip.decompress(path.read_bytes()))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--records",
        type=Path,
        nargs="+",
        required=True,
        help="one metric kind's records.jsonl files",
    )
    parser.add_argument(
        "--confirmation",
        type=Path,
        nargs="+",
        default=[],
        help="confirmation records.jsonl files; only those of the kind's design cells are read",
    )
    parser.add_argument(
        "--stem",
        type=Path,
        required=True,
        help="output stem: writes <stem>.<grain>.summary.json.gz per grain and <stem>.results.md",
    )
    args = parser.parse_args(argv)
    records = [summarize_record(record) for path in args.records for record in _read(path)]
    designs = {_parse_cell(record["cell"]).design for record in records}
    records += [
        summarize_record(record)
        for path in args.confirmation
        for record in _read(path)
        if _parse_cell(record["cell"]).design in designs
    ]
    try:
        write_outputs(records, args.stem)
    except ValueError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
