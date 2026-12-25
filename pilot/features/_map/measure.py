"""Combine line counts, imports and coverage runs into the numbers the map reports.

usage: measure.py SCRATCH

Reads SCRATCH/lines.json, SCRATCH/imports.json and SCRATCH/cov/*.json; writes
SCRATCH/summary.json (per unit and per part of the shared machinery) and
SCRATCH/guide_runs.json (what was run for each guide).

Importing almost any part of today's package loads over two hundred files, so
a file counts as "run" only when a line inside one of its function bodies was
executed: a line that runs when the code is called, not when it is imported.
"""

import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from assignment import ASSIGN, RUNS, place

ROOT = Path(__file__).resolve().parents[3]
PREFIX = len("increment/")
RANDOM = re.compile(
    r"default_rng|np\.random|random_state|RandomState|\brng\b|\bseed\b|bootstrap|monte.?carlo"
    r"|n_sim|replications|draws\b",
    re.I,
)
# Guides with no python example: the run that stands in for them, and what to say.
STAND_INS = {
    "guide-assign-experiments": (
        ["ex-assignment-server"],
        "no Python example; ran `examples/assignment/server.py`, which its shell block runs",
    ),
    "guide-overlapping-experiments": (
        ["ex-overlap", "ex-overlap_power"],
        "no Python example; ran `examples/overlap.py` and `examples/overlap_power.py`, "
        "which its shell blocks run",
    ),
    "guide-sitewide-impact": (
        ["ref-sitewide-calculation"],
        "no Python example; ran the six examples of `reference/sitewide-calculation.md`",
    ),
    "guide-choose-a-method": ([], "no code on the page; not run"),
    "guide-compatibility": ([], "no code on the page; not run"),
}


class Measurements:
    """The inputs, with the lines of each file's function bodies."""

    def __init__(self, scratch: Path) -> None:
        self.lines: dict[str, dict[str, int]] = json.loads((scratch / "lines.json").read_text())
        self.graph: dict[str, dict[str, str]] = json.loads((scratch / "imports.json").read_text())
        self.cov = {
            p.stem: json.loads(p.read_text()) for p in sorted((scratch / "cov").glob("*.json"))
        }
        self.body = {f: body_lines(f) for f in self.lines}
        self.owner = place(self.lines)
        self.evidence = {f: self._evidence(f) for f in self.lines}

    def size(self, path: str) -> int:
        return self.lines[path]["lines"]

    def run_lines(self, run: str) -> dict[str, list[int]]:
        """Executed lines of a run; "name:first" is its first example only."""
        name, _, part = run.partition(":")
        if name not in self.cov:
            sys.exit(f"missing coverage run: {name}")
        return self.cov[name]["first" if part == "first" else "all"]

    def _evidence(self, path: str) -> dict:
        entry: dict = {"call": {}, "first": {}, "imported_in": []}
        for name, run in self.cov.items():
            hit = run["all"].get(path)
            if hit:
                entry["imported_in"].append(name)
                called = len(self.body[path].intersection(hit))
                if called:
                    entry["call"][name] = called
            hit = run.get("first", {}).get(path)
            if hit and self.body[path].intersection(hit):
                entry["first"][name] = len(self.body[path].intersection(hit))
        return entry


def body_lines(path: str) -> set[int]:
    out: set[int] = set()
    for node in ast.walk(ast.parse((ROOT / path).read_text())):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for stmt in node.body:
                out.update(range(stmt.lineno, stmt.end_lineno + 1))
    return out


def sized(m: Measurements, files: list[str]) -> list[tuple[str, int]]:
    return [(f[PREFIX:], m.size(f)) for f in files]


def classify(m: Measurements, files: list[str], runs: list[str]) -> dict:
    """Sort a unit's files by whether its own runs, other runs or no run executed them."""
    own, other, imported, unreached = [], [], [], []
    executed = [m.run_lines(r) for r in runs]
    for f in files:
        e, body = m.evidence[f], m.body[f]
        # a file with no function bodies counts as run when a run imported it
        if any(body.intersection(x.get(f, ())) for x in executed) or (
            not body and any(f in x for x in executed)
        ):
            own.append(f)
        elif e["call"] or (not body and e["imported_in"]):
            other.append(f)
        elif e["imported_in"]:
            imported.append(f)
        else:
            unreached.append(f)
    return {
        "ran_in_own_runs": sized(m, own),
        "ran_in_other_runs": [
            (
                f[PREFIX:],
                m.size(f),
                sorted(m.evidence[f]["call"], key=lambda r, f=f: -m.evidence[f]["call"][r])[:2]
                or m.evidence[f]["imported_in"][:2],
            )
            for f in other
        ],
        "imported_only": sized(m, imported),
        "unreached": sized(m, unreached),
    }


def shared_with(m: Measurements, bucket: str, runs: list[str]) -> list[tuple[str, int, str]]:
    """Files owned elsewhere where the unit's runs execute lines the quickstart does not."""
    baseline = {} if bucket == "u:plain" else m.cov["guide-quickstart"]["all"]
    extra: dict[str, int] = {}
    for run in runs:
        for f, executed in m.run_lines(run).items():
            if f not in m.owner or m.owner[f] == bucket:
                continue
            count = len((set(executed) & m.body[f]) - set(baseline.get(f, ())))
            if count:
                extra[f] = max(extra.get(f, 0), count)
    return sorted(((f[PREFIX:], k, m.owner[f]) for f, k in extra.items()), key=lambda x: -x[1])


def unit_info(m: Measurements, bucket: str, files: list[str]) -> dict:
    runs = RUNS[bucket[2:]]
    info = classify(m, files, runs)
    info["shared"] = shared_with(m, bucket, runs)
    imports: dict[str, int] = defaultdict(int)
    for f in files:
        for g, kind in m.graph[f].items():
            if kind != "type" and m.owner[g].startswith("u:") and m.owner[g] != bucket:
                imports[m.owner[g][2:]] += 1
    info["static_deps"] = dict(sorted(imports.items(), key=lambda kv: -kv[1]))
    executes: dict[str, int] = defaultdict(int)
    for _, count, owner in info["shared"]:
        if owner.startswith("u:"):
            executes[owner[2:]] += count
    info["runtime_deps"] = dict(sorted(executes.items(), key=lambda kv: -kv[1]))
    info["random_hits"] = sum(len(RANDOM.findall((ROOT / f).read_text())) for f in files)
    info["runs"] = runs
    return info


def shared_info(m: Measurements, files: list[str]) -> dict:
    """Units whose own runs execute function bodies in one of these files."""
    return {
        "run_by_units": [
            unit
            for unit, runs in RUNS.items()
            if any(m.body[f].intersection(m.run_lines(r).get(f, ())) for r in runs for f in files)
        ]
    }


def summarise(m: Measurements) -> dict:
    by_bucket: dict[str, list[str]] = defaultdict(list)
    for f, bucket in m.owner.items():
        by_bucket[bucket].append(f)
    buckets = {}
    for bucket in ASSIGN:
        files = sorted(by_bucket[bucket], key=lambda f: -m.size(f))
        info: dict = {
            "lines": sum(m.size(f) for f in files),
            "n": len(files),
            "files": sized(m, files),
        }
        info.update(unit_info(m, bucket, files) if bucket[0] == "u" else shared_info(m, files))
        buckets[bucket] = info
    total = sum(v["lines"] for v in m.lines.values())
    assert sum(i["lines"] for i in buckets.values()) == total, "totals do not add up"
    assert sum(i["n"] for i in buckets.values()) == len(m.lines)
    return {"total": total, "files": len(m.lines), "buckets": buckets, "owner": m.owner}


def files_run(m: Measurements, runs: list[str], part: str = "call") -> int:
    """Files in which any of the named runs executed a function body."""
    imported = {f for run in runs for f in m.cov[run]["first" if part == "first" else "all"]}
    return sum(1 for f in imported if any(m.evidence[f][part].get(run) for run in runs))


def guide_notes(m: Measurements) -> dict[str, str]:
    """One sentence per guide on what was run for it and how many files ran."""
    out = {}
    for name, run in m.cov.items():
        if not name.startswith("guide-") or name.endswith("-noskip"):
            continue
        if name in STAND_INS:
            runs, text = STAND_INS[name]
            if runs:
                imported = {f for r in runs for f in m.cov[r]["all"]}
                text += f"; files that ran: {files_run(m, runs)} of {len(imported)} imported"
            out[name] = text
            continue
        visible = [e for e in run["examples"] if e["visible"]]
        ok = sum(1 for e in visible if e["status"] == "ok")
        skipped = sum(1 for e in visible if e["status"].startswith("SkipTest"))
        text = (
            f"first example (line {run.get('first_line', '?')}): files that ran: "
            f"{files_run(m, [name], 'first')}; all examples ({ok} of {len(visible)} ran): "
            f"{files_run(m, [name])}"
        )
        if skipped:
            text += f" ({skipped} marked skip on the page)"
        if name == "guide-power-analysis":
            lifted = name + "-noskip"
            shown = [e for e in m.cov[lifted]["examples"] if e["visible"]]
            ok = sum(1 for e in shown if e["status"] == "ok")
            text = (
                f"first example (line {m.cov[lifted].get('first_line', '?')}, marked skip on the "
                f"page, run with the skip lifted): files that ran: "
                f"{files_run(m, [lifted], 'first')}; all examples ({ok} of {len(shown)} ran): "
                f"{files_run(m, [lifted])}"
            )
        out[name] = text
    return out


def main(scratch: Path) -> None:
    m = Measurements(scratch)
    summary = summarise(m)
    (scratch / "summary.json").write_text(json.dumps(summary, indent=1))
    (scratch / "guide_runs.json").write_text(json.dumps(guide_notes(m), indent=1))
    names = {"u": "units", "s": "shared machinery", "o": "other"}
    for kind, name in names.items():
        infos = [i for b, i in summary["buckets"].items() if b[0] == kind]
        print(
            f"{name:20s} {sum(i['n'] for i in infos):4d} files "
            f"{sum(i['lines'] for i in infos):7d} lines"
        )
    print(f"{'package':20s} {summary['files']:4d} files {summary['total']:7d} lines")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
