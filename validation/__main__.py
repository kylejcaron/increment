"""`python -m validation`: measure the figures of the pages again."""

import argparse
import importlib
import math
import pkgutil
import re
import shutil
import sys
import textwrap
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from validation import studies as study_modules
from validation._report import Figure, Measured, Study, verdict

ROOT = Path(__file__).resolve().parents[1]

# \xa0 holds together what wrapping must not part.
SAME = (
    "the page is within the simulation's noise of the measurement: "
    "{times}\xa0x the ± shown, plus the page's rounding"
)
EXACT = "the page is the measurement, within the page's rounding"
MOVED = (
    "it is further away: the page or the code has changed. "
    'See "A\xa0figure\xa0that\xa0moved" in validation/README.md'
)
ABSENT = "the page no longer shows the text that the study looks for"
ERROR = "one standard error of the measurement; an exact sum has none"
FEWER = (
    'Quick look: with fewer runs than a study\'s own, "same" is weaker and can miss a real change.'
)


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
        return "no run gave a value"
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
    """What the page says, or the number its words stand for, to hold against a measurement."""
    kind = "" if figure.kind == "about" else f"{figure.kind} "
    if figure.value is None:
        return f"{kind}{figure.shown}"
    scale, suffix = _unit(figure)
    return f"{kind}{_digits(figure.value * scale)}{suffix}"


def _about(figure: Figure, lacking: str | None) -> str:
    """What the figure is, the words the page prints it in and another page that lacks them."""
    text = figure.claim
    if figure.value is not None:
        text += f' ("{figure.shown}")'
    if lacking and lacking != figure.page:
        text += f" (missing from {lacking})"
    return text


def _wrap(text: str, width: int, first: str = "", rest: str = "") -> str:
    """Lines of the width; a word or a path that is longer by itself is left whole."""
    return textwrap.fill(
        text,
        width,
        initial_indent=first,
        subsequent_indent=rest,
        break_long_words=False,
        break_on_hyphens=False,
    )


def _row(widths: Sequence[int], cells: Sequence[str], last: str, width: int) -> str:
    """One row of the table, its last column wrapped where it starts; under it if too narrow."""
    padded = (f"  {cell:<{size}}" for cell, size in zip(cells, widths, strict=True))
    start = f"{''.join(padded)}  "
    if width - len(start) < 30:
        return f"{start.rstrip()}\n{_wrap(last, width, '    ', '    ')}"
    return _wrap(last, width, start, " " * len(start))


def _under(rows: Sequence[tuple[str, str, str]]) -> list[str]:
    """The rows of a study, each page on its own line before the first of its rows."""
    lines: list[str] = []
    above = None
    for _, page, row in rows:
        if page != above:
            lines.append(f"  {page}")
            above = page
        lines.append(row)
    return lines


def _title(one: Study, runs: int) -> str:
    """How many runs a heading names: the study's own, or the size it is run at."""
    if one.runs == 1:
        return "exact sum"
    if runs == one.runs:
        return f"{runs:,} runs"
    if runs < one.runs:
        return f"{runs:,} of its {one.runs:,} runs"
    return f"{runs:,} runs, its own being {one.runs:,}"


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


def _failed(error: Exception, width: int) -> str:
    text = f"failed: {type(error).__name__}: {' '.join(str(error).split())}"
    return _wrap(text, width, "  ", "    ")


def _list(one: Study, root: Path, widths: Sequence[int], width: int) -> list[tuple[str, str, str]]:
    """Whether each figure is on its pages, its page and its row."""
    rows = []
    for figure in one.figures.values():
        lacking = _lacking(figure, root)
        word = "not on page" if lacking else "on page"
        cells = (_says(figure), "no" if lacking else "yes")
        rows.append((word, figure.page, _row(widths, cells, _about(figure, lacking), width)))
    return rows


def _measure(
    one: Study, runs: int, root: Path, widths: Sequence[int], width: int
) -> list[tuple[str, str, str]]:
    """Run one study; each figure's verdict, page and row, once every figure has them."""
    result = one.simulate(runs, np.random.default_rng(one.seed))
    if result.keys() != one.figures.keys():
        raise ValueError(f"returned {sorted(result)} for the figures {sorted(one.figures)}")
    if one.runs != 1 and (bare := [key for key, got in result.items() if got.error is None]):
        raise ValueError(f"no error for {bare}; only an exact sum, with runs=1, has none")
    rows = []
    for key, figure in one.figures.items():
        measured = result[key]
        lacking = _lacking(figure, root)
        word = "not on page" if lacking else verdict(figure, measured, scale=runs / one.runs)
        cells = (_says(figure), _measured(figure, measured), word)
        rows.append((word, figure.page, _row(widths, cells, _about(figure, lacking), width)))
    return rows


def _run(
    one: Study, runs: int, root: Path, widths: Sequence[int], width: int
) -> list[tuple[str, str, str]] | Exception:
    """Run one study and complete its heading; a failure costs the others nothing."""
    start = time.perf_counter()
    try:
        rows = _measure(one, runs, root, widths, width)
    except Exception as error:
        rows = error
    print(f", {_took(time.perf_counter() - start)}")
    return rows


def _close(
    tally: Counter[str], *, listing: bool, sizes: set[float], exact: bool, width: int
) -> list[str]:
    """The count and, after a run, what the words of its rows mean."""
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
    lines = [_wrap(f"{summary}.", width)]
    if listing:
        return lines
    meanings = {}
    if sizes:  # 3.5 errors of the difference of two draws, as `verdict` allows
        low, high = (f"{3.5 * math.sqrt(1 + size):.1f}" for size in (min(sizes), max(sizes)))
        meanings["same"] = SAME.format(times=low if low == high else f"{low} to {high}")
    elif exact:
        meanings["same"] = EXACT
    if tally["moved"]:
        meanings["moved"] = MOVED
    if tally["not on page"]:
        meanings["not on page"] = ABSENT
    if sizes:
        meanings["±"] = ERROR
    lines += [
        _wrap(text, width, f"  {word:<11}  ", " " * 15).replace("\xa0", " ")
        for word, text in meanings.items()
    ]
    if min(sizes, default=1.0) < 1:
        lines.append(_wrap(FEWER, width))
    return lines


def _head(says: Sequence[int], *, listing: bool, width: int) -> list[int]:
    """Print the first line and the head of the table; the widths of its columns."""
    widths = [max([len("Page says"), *says])]
    if listing:
        first = "Each row is a number a docs page prints and a study measures. Nothing is run."
        head, last = ["Page says", "On page"], "What is measured"
        widths += [7]
    else:
        first = "Each row is a number that a docs page prints, measured again by this run."
        head, last = ["Page says", "Measured", "Result"], "What was measured"
        widths += [19, 6]
    print(f"{_wrap(first, width)}\n")
    print(_row(widths, head, last, width))
    print(_row(widths, ["-" * size for size in widths], "-" * len(last), width))
    return widths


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
    chosen = [(name, studies[name]) for name in args.names or studies]
    width = max(60, shutil.get_terminal_size((80, 24)).columns)
    says = [
        len(_says(figure))
        for _, found in chosen
        if not isinstance(found, Exception)
        for one in found
        for figure in one.figures.values()
    ]
    widths = _head(says, listing=args.list, width=width)
    good = "on page" if args.list else "same"
    tally: Counter[str] = Counter()
    apart: list[str] = []  # what needs a look, printed again: each study's rows under its name
    sizes: set[float] = set()  # of each simulated study that ran: its runs over its own
    exact = False  # whether an exact sum ran
    for name, found in chosen:
        if isinstance(found, Exception):
            failed = _failed(found, width)
            print(f"{name}\n{failed}")
            apart += [name, failed]
            tally["failed"] += 1
            continue
        for one in found:
            label = f"{name}.{one.name}"
            if args.list:
                print(f"{label}, {_title(one, one.runs)}")
                rows = _list(one, root, widths, width)
            else:
                runs = one.runs if args.runs is None else args.runs
                print(f"{label}, {_title(one, runs)}", end="", flush=True)
                rows = _run(one, runs, root, widths, width)
                if isinstance(rows, Exception):
                    failed = _failed(rows, width)
                    print(failed)
                    apart += [label, failed]
                    tally["failed"] += 1
                    continue
                if one.runs == 1:  # an exact sum has no size
                    exact = True
                else:
                    sizes.add(runs / one.runs)
            print(*_under(rows), sep="\n")
            tally.update(word for word, _, _ in rows)
            if others := [row for row in rows if row[0] != good]:
                apart += [label, *_under(others)]
    print()
    for line in _close(tally, listing=args.list, sizes=sizes, exact=exact, width=width):
        print(line)
    if apart:
        print("\nNeeds a look:", *apart, sep="\n")
    return 1 if tally["moved"] or tally["not on page"] or tally["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
