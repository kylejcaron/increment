"""Run a page's python examples, or a script, under line coverage of increment/.

usage: cover.py SCRATCH NAME guide|guide-noskip|script|probe TARGET [ARGS...]

guide         the ```python examples of a Markdown page, parsed with Sybil as
              the repository's conftest does (one namespace, skip markers obeyed)
guide-noskip  the same with the page's skip markers ignored
script        a file under examples/, run from a copy so the tree is not written to
probe         a file under probes/, run in place

TARGET is a path from the repository root. Writes SCRATCH/cov/NAME.json with,
per file under increment/, the executed line numbers after the first visible
example that ran ("first") and at the end ("all").
"""

import contextlib
import io
import json
import os
import runpy
import shutil
import sys
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path

import coverage

ROOT = Path(__file__).resolve().parents[3]
Snapshot = Callable[[], dict[str, list[int]]]


def run_guide(target: str, result: dict, snapshot: Snapshot, *, skip: bool) -> None:
    from sybil import Sybil
    from sybil.parsers.markdown import PythonCodeBlockParser, SkipParser

    text = (ROOT / target).read_text()
    parsers = [PythonCodeBlockParser(), *([SkipParser()] if skip else [])]
    result["examples"] = []
    for example in Sybil(parsers=parsers).parse(ROOT / target).examples():
        region = text[example.region.start : example.region.end]
        visible = region.lstrip().startswith("```python")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                example.evaluate()
            status = "ok"
        except Exception as exc:
            status = f"{type(exc).__name__}: {str(exc)[:300]}"
            result["errors"].append({"line": example.line, "error": status})
        if visible and status == "ok" and "first" not in result:
            executed = snapshot()
            if executed:
                result["first"] = executed
                result["first_line"] = example.line
        result["examples"].append({"line": example.line, "visible": visible, "status": status})
    if "first" not in result:
        result["first"] = snapshot()


def run_file(script: Path, args: list[str], result: dict, snapshot: Snapshot) -> None:
    sys.argv = [str(script), *args]
    try:
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            result["errors"].append({"error": f"SystemExit {exc.code}"})
    except Exception:
        result["errors"].append({"error": traceback.format_exc()[-1500:]})
    result["stdout_tail"] = buf.getvalue()[-600:]
    result["first"] = snapshot()


def main(scratch: Path, name: str, mode: str, target: str, args: list[str]) -> None:
    sys.dont_write_bytecode = True
    sys.path[0] = str(ROOT)
    (scratch / "cov").mkdir(parents=True, exist_ok=True)
    (scratch / "work").mkdir(parents=True, exist_ok=True)
    cov = coverage.Coverage(
        data_file=None, source=[str(ROOT / "increment")], config_file=False, branch=False
    )

    def snapshot() -> dict[str, list[int]]:
        cov.stop()
        data = cov.get_data()
        out = {}
        for path in sorted(data.measured_files()):
            lines = data.lines(path) or []
            if lines:
                out[os.path.relpath(path, ROOT)] = sorted(lines)
        cov.start()
        return out

    result: dict = {"name": name, "mode": mode, "target": target, "errors": []}
    cov.start()
    work = tempfile.TemporaryDirectory(dir=scratch / "work")
    os.chdir(work.name)
    try:
        if mode in ("guide", "guide-noskip"):
            run_guide(target, result, snapshot, skip=mode == "guide")
        elif mode == "script":
            ignore = shutil.ignore_patterns("__pycache__")
            shutil.copytree(ROOT / "examples", Path(work.name) / "examples", ignore=ignore)
            sys.path.insert(0, str((Path(work.name) / target).parent))
            run_file(Path(work.name) / target, args, result, snapshot)
        elif mode == "probe":
            run_file(ROOT / target, args, result, snapshot)
        else:
            sys.exit(f"unknown mode: {mode}")
    finally:
        result["all"] = snapshot()
        cov.stop()
        os.chdir(scratch)
        work.cleanup()

    (scratch / "cov" / f"{name}.json").write_text(json.dumps(result))
    ok = sum(1 for e in result.get("examples", []) if e["status"] == "ok")
    print(
        f"{name}: files first={len(result.get('first', {}))} all={len(result['all'])} "
        f"examples_ok={ok}/{len(result.get('examples', []))} errors={len(result['errors'])}"
    )
    for error in result["errors"][:5]:
        print("   ", json.dumps(error)[:400])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
