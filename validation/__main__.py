"""`python -m validation`: measure the figures of the pages again."""

import argparse
import importlib
import math
import pkgutil
import re
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from validation import studies as study_modules
from validation._report import Figure, Measured, Study, verdict

ROOT = Path(__file__).resolve().parents[1]

SAME = "same: within about five standard errors, plus the page's rounding."
# The allowance is 3.5 errors times sqrt(1 + runs / the study's own): five only at its own size.
RESIZED = (
    "same: within what a run of this size allows, plus the page's rounding; "
    "that is about five standard errors only at a study's own size."
)
ERROR = "± is one standard error of the measurement."
MOVED = 'moved: further apart than that. See "A figure that moved" in validation/README.md.'
FEWER = 'Fewer runs than a study declares make "same" weaker: it can miss a real change.'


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


def _unit(figure: Figure) -> tuple[float, str]:
    """The scale and the suffix of the unit a page prints its figure in."""
    if "%" in figure.shown and (figure.value is None or abs(figure.value) <= 1):
        return 100.0, "%"
    if figure.value is None and " of " in figure.shown:
        total = figure.shown.rsplit(" of ", 1)[1]
        return float(total.replace(",", "")), f" of {total}"
    return 1.0, ""


def _digits(value: float) -> str:
    """A number to 4 significant digits, never in scientific notation, with commas."""
    text = np.format_float_positional(float(f"{value:.4g}"), trim="-")
    whole, dot, rest = text.partition(".")
    return re.sub(r"\B(?=(?:\d{3})+$)", ",", whole) + dot + rest


def _measured(figure: Figure, measured: Measured) -> str:
    """A measurement in the page's unit, to the digits its error supports."""
    if math.isnan(measured.value):
        return "nothing: no run gave a value"
    scale, suffix = _unit(figure)
    value = measured.value * scale
    error = None if measured.error is None else measured.error * scale
    sign = "+" if figure.shown.startswith("+") and value >= 0 else ""
    if error is None or not error > 0 or not math.isfinite(error):
        return f"{sign}{_digits(value)}{suffix}"
    lead, exponent = f"{error:.1e}".split("e")
    decimals = max(0, (1 if lead[0] in "12" else 0) - int(exponent))
    return f"{sign}{value:,.{decimals}f}{suffix} ± {error:,.{decimals}f}"


def _says(figure: Figure) -> str:
    """What the page says: its number, or its words with the number they stand for."""
    kind = "" if figure.kind == "about" else f"{figure.kind} "
    if figure.value is None:
        return f"says {kind}{figure.shown}"
    scale, suffix = _unit(figure)
    return f'says "{figure.shown}", read as {kind}{_digits(figure.value * scale)}{suffix}'


def _figure(figure: Figure, word: str, lacking: str | None, measured: Measured | None) -> str:
    """The verdict and the claim, then what the page says and, in a run, what was measured."""
    if lacking == figure.page:
        says = "no longer shows " + (figure.shown if figure.value is None else f'"{figure.shown}"')
    else:
        says = _says(figure) + (f", which {lacking} no longer shows" if lacking else "")
    if measured is not None:
        says += f"; measured {_measured(figure, measured)}"
    return f"  {word:<13}{figure.claim}\n{' ' * 15}{figure.page} {says}"


def _title(one: Study, runs: int) -> str:
    """How many runs a heading names: the study's own, or the size it is run at."""
    if one.runs == 1:
        return "an exact sum"
    if runs == one.runs:
        return f"{runs:,} runs"
    return f"{runs:,} runs, where the study declares {one.runs:,}"


def _took(seconds: float) -> str:
    if seconds < 1:
        return "under 1 s"
    total = int(seconds)
    if total < 60:
        return f"{total} s"
    minutes, rest = divmod(total, 60)
    if minutes < 60:
        return f"{minutes} min {rest} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min"


def _heading(text: str, blocks: int) -> None:
    """The heading of a block, flushed before its study runs; a blank line sets it apart."""
    print(f"\n{text}" if blocks else text, flush=True)


def _error(error: Exception) -> str:
    return f"{type(error).__name__}: {' '.join(str(error).split())}"


def _list(one: Study, root: Path) -> Counter[str]:
    tally: Counter[str] = Counter()
    for figure in one.figures.values():
        page = _lacking(figure, root)
        word = "not on page" if page else "on page"
        print(_figure(figure, word, page, None))
        tally[word] += 1
    return tally


def _measure(one: Study, runs: int, root: Path) -> list[tuple[str, str]]:
    """Run one study; each figure's verdict and its lines, once every figure has them."""
    result = one.simulate(runs, np.random.default_rng(one.seed))
    if result.keys() != one.figures.keys():
        raise ValueError(f"returned {sorted(result)} for the figures {sorted(one.figures)}")
    if one.runs != 1 and (bare := [key for key, got in result.items() if got.error is None]):
        raise ValueError(f"no error for {bare}; only an exact sum, with runs=1, has none")
    rows = []
    for key, figure in one.figures.items():
        measured = result[key]
        page = _lacking(figure, root)
        word = "not on page" if page else verdict(figure, measured, scale=runs / one.runs)
        rows.append((word, _figure(figure, word, page, measured)))
    return rows


def _run(one: Study, runs: int, root: Path) -> Counter[str]:
    """Run one study; a failure is named and costs the others nothing."""
    start = time.perf_counter()
    tally: Counter[str] = Counter()
    try:
        rows = _measure(one, runs, root)
    except Exception as error:
        print(f"  failed       {_error(error)}")
        tally["failed"] += 1
    else:
        for word, text in rows:
            print(text)
            tally[word] += 1
    print(f"  took {_took(time.perf_counter() - start)}")
    return tally


def _close(tally: Counter[str], *, listing: bool, sizes: set[float]) -> list[str]:
    """The last lines: how the figures came out, and what the words mean."""
    if listing:
        words = (("on page", "on their pages"), ("not on page", "not on page"))
    else:
        words = (("same", "same"), ("moved", "moved"), ("not on page", "not on page"))
    counts = [f"{tally[word]} {text}" for word, text in words if tally[word]]
    figures = sum(tally[word] for word, _ in words)
    shown = ", ".join(counts) or f"0 {words[0][1]}"
    summary = f"{figures} {'figure' if figures == 1 else 'figures'}: {shown}"
    studies = tally["failed"]
    if studies:
        summary += f"; {studies} {'study' if studies == 1 else 'studies'} failed"
    if listing:
        return [f"{summary}. Nothing was run."]
    lines = [f"{summary}.", SAME if sizes <= {1.0} else RESIZED, ERROR]
    if tally["moved"]:
        lines.append(MOVED)
    if min(sizes, default=1.0) < 1:
        lines.append(FEWER)
    return lines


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
    tally: Counter[str] = Counter()
    blocks = 0
    sizes: set[float] = set()  # of each simulated study: its runs over its own
    for name in args.names or studies:
        found = studies[name]
        if isinstance(found, Exception):
            _heading(name, blocks)
            blocks += 1
            print(f"  failed       {_error(found)}")
            tally["failed"] += 1
            continue
        for one in found:
            label = f"{name}.{one.name}"
            if args.list:
                _heading(f"{label}: {_title(one, one.runs)}", blocks)
                tally.update(_list(one, root))
            else:
                runs = one.runs if args.runs is None else args.runs
                _heading(f"{label}: {_title(one, runs)}", blocks)
                if one.runs != 1:  # an exact sum has no size
                    sizes.add(runs / one.runs)
                tally.update(_run(one, runs, root))
            blocks += 1
    print()
    for line in _close(tally, listing=args.list, sizes=sizes):
        print(line)
    return 1 if tally["moved"] or tally["not on page"] or tally["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
