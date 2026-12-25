"""Check pilot/FEATURES.md against the files on disk, without the other scripts.

usage: verify.py [FEATURES.md]

Reads every "`path.py` N" entry from the units table, the shared machinery
table and the "Other" table, and checks that each .py file under increment/
appears exactly once with its `wc -l` count and that the totals printed in
section 4 are the sums of those entries.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ENTRY = re.compile(r"`([A-Za-z0-9_/]+\.py)` ([0-9,]+)")
TOTAL = re.compile(r"\| (?:\*\*)?([0-9,]+)(?:\*\*)? \|$", flags=re.M)


def section(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


def column(block: str, header: str, index: int) -> list[str]:
    """One column of the Markdown table whose header row starts with `header`."""
    lines = block.splitlines()
    first = next(k for k, line in enumerate(lines) if line.startswith(header))
    cells = []
    for line in lines[first + 2 :]:
        if not line.startswith("|"):
            break
        cells.append(line.strip().strip("|").split("|")[index].strip())
    return cells


def listed(text: str) -> tuple[dict[str, int], dict[str, int]]:
    """The line count listed for each file, and the listed total of each group."""
    groups = {
        "units": column(section(text, "## 1. Units", "## 2. Shared"), "| Unit |", 4),
        "shared": column(section(text, "## 2. Shared", "## 3. Order"), "| Part |", 2),
        "other": column(section(text, "\nOther:\n", "Units, largest first"), "| Name |", 1),
    }
    files: dict[str, int] = {}
    totals = {}
    for name, cells in groups.items():
        before = sum(files.values())
        for cell in cells:
            for path, count in ENTRY.findall(cell):
                if path in files:
                    sys.exit(f"listed twice: {path}")
                files[path] = int(count.replace(",", ""))
        totals[name] = sum(files.values()) - before
    return files, totals


def on_disk() -> dict[str, int]:
    out = {}
    for path in sorted((ROOT / "increment").rglob("*.py")):
        wc = subprocess.run(["wc", "-l", str(path)], capture_output=True, text=True, check=True)
        out[path.relative_to(ROOT / "increment").as_posix()] = int(wc.stdout.split()[0])
    return out


def main(features: Path) -> int:
    text = features.read_text()
    files, totals = listed(text)
    disk = on_disk()
    missing = sorted(set(disk) - set(files))
    extra = sorted(set(files) - set(disk))
    wrong = sorted(p for p in files if p in disk and files[p] != disk[p])
    print(
        f"files on disk {len(disk)}, files listed {len(files)}, missing {missing}, "
        f"not on disk {extra}, wrong counts {wrong}"
    )
    print(f"listed totals: {totals}, sum {sum(totals.values())}; wc -l total {sum(disk.values())}")
    numbers = TOTAL.findall(section(text, "## 4. Totals", "\nOther:\n"))[:4]
    stated = dict(
        zip(
            ("units", "shared", "other", "sum"),
            (int(x.replace(",", "")) for x in numbers),
            strict=True,
        )
    )
    print(f"stated in section 4: {stated}")
    ok = (
        not (missing or extra or wrong)
        and sum(totals.values()) == sum(disk.values()) == stated["sum"]
        and all(stated[k] == totals[k] for k in totals)
    )
    print("OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    default = ROOT / "pilot" / "FEATURES.md"
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else default))
