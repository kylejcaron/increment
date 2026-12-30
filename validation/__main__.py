"""`python -m validation`: measure the figures of the pages again."""

import argparse
import importlib
import pkgutil
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from validation import studies as study_modules
from validation._report import Figure, Study, verdict

ROOT = Path(__file__).resolve().parents[1]


def _topic(text: str) -> str:
    """A topic as its guide names it: `small-samples` is the study `small_samples`."""
    return text.replace("-", "_")


def _runs(text: str) -> int:
    try:
        runs = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("a whole number of runs, at least 2") from None
    if runs < 2:
        raise argparse.ArgumentTypeError("a simulated study needs at least 2 runs for an error")
    return runs


def _found() -> dict[str, list[Study] | Exception]:
    """Each module's studies in the order they are defined, or why it cannot be imported."""
    found: dict[str, list[Study] | Exception] = {}
    for info in pkgutil.iter_modules(study_modules.__path__):
        try:
            module = importlib.import_module(f"{study_modules.__name__}.{info.name}")
        except Exception as error:
            found[info.name] = error
            continue
        found[info.name] = [value for value in vars(module).values() if isinstance(value, Study)]
    return found


def _lacking(figure: Figure, root: Path) -> str | None:
    """The first page of the figure that does not show its text as a whole number."""
    shown = figure.shown
    start = r"\b" if shown[0].isalpha() else r"(?<![\d.,])"
    end = r"\b" if shown[-1].isalpha() else r"(?!,?\d|\.\d)"  # "half" is not in "behalf"
    whole = re.compile(f"{start}{re.escape(shown)}{end}")
    places = [(figure.page, figure.near)]
    places += [(one, None) if isinstance(one, str) else one for one in figure.also]
    for page, near in places:
        path = root / page
        if not path.is_file():
            return page
        text = path.read_text(encoding="utf-8")
        lines = [text] if near is None else [line for line in text.splitlines() if near in line]
        if not any(whole.search(line) for line in lines):
            return page
    return None


def _failed(label: str, error: Exception) -> None:
    print(f"{label}  {type(error).__name__}: {' '.join(str(error).split())}")


def _list(label: str, one: Study, root: Path) -> bool:
    ok = True
    for figure in one.figures.values():
        page = _lacking(figure, root)
        ok = ok and page is None
        note = "" if page is None else f"  not on page {page}"
        print(f"{label}  {figure.page}  {figure.claim}  {figure.shown}{note}")
    return ok


def _measure(label: str, one: Study, runs: int, root: Path) -> bool:
    """Run one study and print a line for each of its figures."""
    result = one.simulate(runs, np.random.default_rng(one.seed))
    if result.keys() != one.figures.keys():
        raise ValueError(f"returned {sorted(result)} for the figures {sorted(one.figures)}")
    if one.runs != 1 and (bare := [key for key, got in result.items() if got.error is None]):
        raise ValueError(f"no error for {bare}; only an exact sum, with runs=1, has none")
    ok = True
    for key, figure in one.figures.items():
        measured = result[key]
        if page := _lacking(figure, root):
            word = f"not on page {page}"
        else:
            word = verdict(figure, measured, scale=runs / one.runs)
        ok = ok and word == "same"
        error = "-" if measured.error is None else f"{measured.error:.2g}"
        print(
            f"{label}  {figure.page}  {figure.claim}  {figure.shown}  "
            f"{measured.value:.4g}  {error}  {runs}  {word}"
        )
    return ok


def _run(label: str, one: Study, runs: int, root: Path) -> bool:
    """`_measure`, timed; a study that fails is named and costs the others nothing."""
    start = time.perf_counter()
    try:
        ok = _measure(label, one, runs, root)
    except Exception as error:
        _failed(label, error)
        ok = False
    print(f"{label}  {time.perf_counter() - start:.1f} s", flush=True)
    return ok


def main(
    argv: Sequence[str] | None = None,
    studies: Mapping[str, Sequence[Study] | Exception] | None = None,
    root: Path = ROOT,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m validation", description=__doc__)
    parser.add_argument(
        "names", nargs="*", type=_topic, help="the studies to run; all of them if none"
    )
    parser.add_argument("--list", action="store_true", help="print every figure; run nothing")
    parser.add_argument("--runs", type=_runs, help="replace each study's own number of runs")
    args = parser.parse_args(argv)
    if studies is None:
        studies = _found()
    if unknown := [name for name in args.names if name not in studies]:
        parser.error(f"no study named {', '.join(unknown)}; known: {', '.join(sorted(studies))}")
    ok = True
    for name in args.names or studies:
        found = studies[name]
        if isinstance(found, Exception):
            _failed(name, found)
            ok = False
            continue
        for one in found:
            label = f"{name}.{one.name}"
            if args.list:
                ok &= _list(label, one, root)
            else:
                ok &= _run(label, one, one.runs if args.runs is None else args.runs, root)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
