"""Rewrite pilot/FEATURES.md from today's package.

usage: regenerate.py SCRATCH [--out FILE] [--jobs N] [--keep-coverage]

Counts lines and imports, runs every guide, reference page, example script and
probe under coverage (N at a time, 4 by default), combines the measurements
and writes the file. Everything it measures is kept in SCRATCH; --keep-coverage
reuses the coverage runs already there. The checkout must be the tree at tag
`answer-key-2026-12-25` with its `.venv`; the result depends on both.
"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import count
import imports
import measure
import render

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def runs(scratch: Path) -> list[list[str]]:
    """The coverage runs: name, mode, target and arguments of each."""
    out = []
    for prefix, folder in (("guide", "docs/guides"), ("ref", "docs/reference")):
        for page in sorted((ROOT / folder).glob("*.md")):
            out.append([f"{prefix}-{page.stem}", "guide", f"{folder}/{page.name}"])
    out += [["doc-README", "guide", "README.md"], ["doc-api", "guide", "docs/api.md"]]
    arguments = {
        "overlap": [str(ROOT / "tests/fixtures/overlap/sdk_config.json")],
        "interaction_discovery": [str(scratch / "interaction.html")],
    }
    for script in sorted((ROOT / "examples").glob("[a-z]*.py")):
        extra = arguments.get(script.stem, [])
        out.append([f"ex-{script.stem}", "script", f"examples/{script.name}", *extra])
    out.append(["ex-assignment-server", "script", "examples/assignment/server.py"])
    for probe in sorted((HERE / "probes").glob("*.py")):
        out.append([f"probe-{probe.stem}", "probe", probe.relative_to(ROOT).as_posix()])
    # the first example of the power guide is marked skip on the page; run it too
    out.append(["guide-power-analysis-noskip", "guide-noskip", "docs/guides/power-analysis.md"])
    return out


def cover(scratch: Path, run: list[str]) -> str:
    """Run one coverage job in its own process; return its summary line."""
    done = subprocess.run(
        [sys.executable, "-B", str(HERE / "cover.py"), str(scratch), *run],
        capture_output=True,
        text=True,
        timeout=3600,
        check=False,
    )
    (scratch / "logs" / f"{run[0]}.log").write_text(done.stdout + done.stderr)
    if done.returncode != 0 or not (scratch / "cov" / f"{run[0]}.json").exists():
        sys.exit(f"coverage run failed: {run[0]} (see {scratch / 'logs' / run[0]}.log)")
    return done.stdout.splitlines()[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--out", type=Path, default=render.DEFAULT_OUT)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--keep-coverage", action="store_true")
    args = parser.parse_args()
    scratch = args.scratch.resolve()
    (scratch / "logs").mkdir(parents=True, exist_ok=True)
    if not args.keep_coverage:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            summaries = list(pool.map(lambda run: cover(scratch, run), runs(scratch)))
        incomplete = [line for line in summaries if not line.endswith("errors=0")]
        print(
            f"coverage runs {len(summaries)}; with an example skipped by its page or failed: "
            f"{len(incomplete)} (each is named with its reason in {scratch / 'logs'})"
        )
        for line in incomplete:
            print("  ", line)
    count.main(scratch / "lines.json")
    imports.main(scratch / "imports.json")
    measure.main(scratch)
    render.main(scratch, args.out.resolve())


if __name__ == "__main__":
    main()
