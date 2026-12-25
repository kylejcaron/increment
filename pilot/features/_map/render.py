"""Write pilot/FEATURES.md from the measurements in a scratch directory.

usage: render.py SCRATCH [OUT.md]

Reads SCRATCH/summary.json and SCRATCH/guide_runs.json (written by measure.py)
and the hand-written columns in text.py, and counts the core under pilot/incr/.
"""

import json
import sys
from pathlib import Path

import text
from count import physical_lines

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "pilot" / "FEATURES.md"


def n(x: int) -> str:
    return f"{x:,}"


def units(buckets: dict) -> list[str]:
    return [b[2:] for b in buckets if b.startswith("u:")]


def group(buckets: dict, kind: str) -> tuple[int, int]:
    """Files and lines of every bucket of one kind ("u", "s" or "o")."""
    infos = [i for b, i in buckets.items() if b[0] == kind]
    return sum(i["n"] for i in infos), sum(i["lines"] for i in infos)


def cell_files(info: dict) -> str:
    own = {f for f, _ in info["ran_in_own_runs"]}
    other = {f for f, *_ in info["ran_in_other_runs"]}
    parts = []
    for f, size in info["files"]:
        mark = "" if f in own else ("‡" if f in other else "†")
        parts.append(f"`{f}` {n(size)}{mark}")
    return f"**{n(info['lines'])}** in {info['n']}: " + ", ".join(parts)


def cell_shared(info: dict) -> str:
    shared = info["shared"]
    if not shared:
        return "none measured"
    top = ", ".join(f"`{f}` {n(k)}" for f, k, _ in shared[:6])
    rest = len(shared) - 6
    tail = f", and {rest} more" if rest > 0 else ""
    return f"{n(sum(k for _, k, _ in shared))} lines in {len(shared)} files: {top}{tail}"


def units_section(buckets: dict) -> list[str]:
    names = units(buckets)
    assert list(text.META) == names, set(text.META) ^ set(names)
    out = list(text.UNITS_INTRO)
    for unit in names:
        info = buckets["u:" + unit]
        what, entry, docs, deps, rand, warehouse, status = text.META[unit]
        out.append(
            f"| `{unit}` | {what} | {entry} | {docs} | {cell_files(info)} | {cell_shared(info)} "
            f"| {deps} | {rand} | {warehouse} | {status} |"
        )
    files, lines = group(buckets, "u")
    infos = [buckets["u:" + unit] for unit in names]
    unrun = sum(size for i in infos for _, size in i["imported_only"] + i["unreached"])
    elsewhere = sum(size for i in infos for _, size, *_ in i["ran_in_other_runs"])
    out += [
        "",
        f"The {len(names)} units hold {n(lines)} lines in {files} files. Of those lines, "
        f"{n(lines - unrun - elsewhere)} are in files that ran in their own unit's run, "
        f"{n(elsewhere)} in files marked ‡ and {n(unrun)} in files marked †.",
        "",
    ]
    return out + text.NO_FILES_OF_THEIR_OWN


def shared_section(buckets: dict) -> list[str]:
    names = units(buckets)
    out = list(text.SHARED_INTRO)
    for bucket, info in buckets.items():
        if not bucket.startswith("s:"):
            continue
        what, core = text.SHARED_NOTE[bucket[2:]]
        users = info["run_by_units"]
        missing = [u for u in names if u not in users]
        if not missing:
            used = f"all {len(names)} units"
        elif len(users) > len(names) / 2:
            used = f"{len(users)} of {len(names)} units; all but " + ", ".join(
                f"`{u}`" for u in missing
            )
        else:
            used = f"{len(users)} of {len(names)} units: " + ", ".join(f"`{u}`" for u in users)
        files = ", ".join(f"`{f}` {n(size)}" for f, size in info["files"])
        out.append(
            f"| {bucket[2:]} | {what} | {files} | {n(info['lines'])} in {info['n']} | {used} | {core} |"
        )
    files, lines = group(buckets, "s")
    core = [physical_lines(p) for p in (ROOT / "pilot" / "incr").glob("*.py")]
    switchback = sum(
        physical_lines(p) for p in (ROOT / "pilot" / "incr" / "switchback").rglob("*.py")
    )
    out += [
        "",
        f"Shared machinery is {n(lines)} lines in {files} files. The core that replaces it is "
        f"{n(sum(core))} lines in {len(core)} files (`pilot/incr/*.py`, counted the same way; "
        f"the switchback package beside it is {n(switchback)} more).",
    ]
    return out + text.SHARED_OUTRO


def split_row(unit: str, info: dict, parts: list[tuple[str, list[str] | None]]) -> str:
    """One row of the split table; the parts must cover the unit's files exactly once."""
    sizes = dict(info["files"])
    named: list[str] = []
    resolved: list[tuple[str, list[str] | None]] = []
    for label, names in parts:
        files = None
        if names is not None:
            files = []
            for name in names:
                files += [f for f in sizes if f.startswith(name)] if name.endswith("/") else [name]
            named += files
        resolved.append((label, files))
    cells = []
    for label, files in resolved:
        if files is None:
            files = [f for f in sizes if f not in named]
            named += files
        cells.append(f"{label} {n(sum(sizes[f] for f in files))}")
    assert sorted(named) == sorted(sizes), (unit, set(named) ^ set(sizes))
    return f"| `{unit}` | {n(info['lines'])} | " + "; ".join(cells) + " |"


def order_section(buckets: dict) -> list[str]:
    def size(unit: str) -> str:
        return n(buckets["u:" + unit]["lines"])

    assert len(text.START_NOW) == 13
    out = list(text.ORDER_INTRO)
    out += [f"| `{unit}` | {size(unit)} | {note} |" for unit, note in text.START_NOW]
    out += text.WAITS_INTRO
    out += [f"| `{unit}` | {size(unit)} | {waits} | {why} |" for unit, waits, why in text.WAITS]
    out += text.SPLITS_INTRO
    out += [split_row(unit, buckets["u:" + unit], parts) for unit, parts in text.SPLITS]
    out += text.SPLITS_OUTRO
    holdout = next(i for b, i in buckets.items() if b.startswith("o:persistent"))
    sizes = {
        "holdout": n(holdout["lines"]),
        "simulate": size("simulate"),
        "trends": size("metric-trends"),
        "absorption": size("absorption"),
    }
    return out + [line.format(**sizes) for line in text.NOT_REWRITTEN]


def totals_section(summary: dict) -> list[str]:
    buckets = summary["buckets"]
    names = units(buckets)
    (unit_files, unit_lines), (shared_files, shared_lines), (other_files, other_lines) = (
        group(buckets, kind) for kind in "uso"
    )
    assert unit_lines + shared_lines + other_lines == summary["total"]
    assert unit_files + shared_files + other_files == summary["files"]
    others = [(b[2:], i) for b, i in buckets.items() if b.startswith("o:")]
    out = [
        "## 4. Totals",
        "",
        "| Group | Files | Lines |",
        "|---|---|---|",
        f"| Units ({len(names)}) | {unit_files} | {n(unit_lines)} |",
        f"| Shared machinery ({sum(1 for b in buckets if b.startswith('s:'))} parts) "
        f"| {shared_files} | {n(shared_lines)} |",
        f"| Other ({len(others)} named below) | {other_files} | {n(other_lines)} |",
        f"| **Sum** | **{unit_files + shared_files + other_files}** "
        f"| **{n(unit_lines + shared_lines + other_lines)}** |",
        f"| Package, counted by `count.py` | {summary['files']} | {n(summary['total'])} |",
        "",
        "Other:",
        "",
        "| Name | Files, with lines | Lines |",
        "|---|---|---|",
    ]
    for name, info in others:
        files = ", ".join(f"`{f}` {n(size)}" for f, size in info["files"])
        out.append(f"| {name} | {files} | {n(info['lines'])} |")
    out += ["", "Units, largest first:", "", "| Unit | Files | Lines |", "|---|---|---|"]
    for unit in sorted(names, key=lambda u: -buckets["u:" + u]["lines"]):
        info = buckets["u:" + unit]
        out.append(f"| `{unit}` | {info['n']} | {n(info['lines'])} |")
    out += [
        f"| **all units** | **{unit_files}** | **{n(unit_lines)}** |",
        "",
        text.LINE_COUNT_NOTE.format(files=summary["files"], total=n(summary["total"])),
        "",
    ]
    return out


def lands_section(guide_runs: dict[str, str]) -> list[str]:
    out = [
        "## Where each item on the owner's list lands",
        "",
        "| Owner's item | Unit |",
        "|---|---|",
    ]
    out += [f"| {item} | {unit} |" for item, unit in text.OWNER_ITEMS]
    out += [
        "",
        "## Where each guide and reference page lands",
        "",
        "| Guide (`docs/guides/`) | Unit | Run under coverage |",
        "|---|---|---|",
    ]
    out += [f"| {guide} | {unit} | {guide_runs['guide-' + guide]} |" for guide, unit in text.GUIDES]
    out += ["", "| Reference page (`docs/reference/`) | Unit |", "|---|---|"]
    out += [f"| {page} | {unit} |" for page, unit in text.REFERENCES]
    return out + [""]


def render(scratch: Path) -> str:
    summary = json.loads((scratch / "summary.json").read_text())
    guide_runs = json.loads((scratch / "guide_runs.json").read_text())
    buckets = summary["buckets"]
    head = [line.format(files=summary["files"], total=n(summary["total"])) for line in text.HEAD]
    lines = (
        head
        + units_section(buckets)
        + shared_section(buckets)
        + order_section(buckets)
        + totals_section(summary)
        + lands_section(guide_runs)
    )
    return "\n".join(lines) + "\n"


def main(scratch: Path, out: Path = DEFAULT_OUT) -> None:
    content = render(scratch)
    out.write_text(content)
    print(f"wrote {out} ({content.count(chr(10))} lines)")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), *(Path(p).resolve() for p in sys.argv[2:3]))
