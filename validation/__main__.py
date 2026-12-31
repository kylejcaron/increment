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
from typing import Any, NamedTuple

import numpy as np

from validation import _tools
from validation import studies as study_modules
from validation._report import Figure, Measured, Section, Study, read, verdict

ROOT = Path(__file__).resolve().parents[1]

# \xa0 holds together what wrapping must not part; it prints as a space.
MOVED = (
    "the gap is more than the simulation's noise, so the page or the code has changed. "
    'See "A\xa0figure\xa0that\xa0moved" in validation/README.md'
)
ABSENT = "the page no longer shows the text that the study looks for"
NOISE = '"±" is that noise: one standard error.'
QUICK = (
    'This was a quick run. "±" is its noise, one standard error; the verdicts are those of the '
    "full run. It can miss a real change."
)
RUN_HEAD = ("What was measured", "Docs say", "We measured", "Match")
LIST_HEAD = ("What is measured", "Docs say", "In docs")
ANSWER_HEAD = ("What we tried", "Right answer", "We got", "Verdict")
REFERENCE_HEAD = ("What we compared", "Other tool", "Theirs", "Ours", "Same")


class Entry(NamedTuple):
    study: str  # "caps.accuracy"
    page: str
    claim: str
    says: str
    measured: str  # "" when nothing is run
    kind: str  # "same", "moved" or "absent"
    got: str = ""  # the measurement as a reader sees it, without its error
    noise: str = ""  # that error, where the run is smaller than the study's own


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


Found = dict[str, list[Study] | Exception]


def _found() -> tuple[Found, dict[str, tuple[Section, ...]]]:
    """Each module's studies in the order they are defined, or why it cannot be imported;
    and each module's sections."""
    found: Found = {}
    sections: dict[str, tuple[Section, ...]] = {}
    for info in pkgutil.iter_modules(study_modules.__path__):
        try:
            module = importlib.import_module(f"{study_modules.__name__}.{info.name}")
        except Exception as error:
            found[info.name] = error
            continue
        found[info.name] = [value for value in vars(module).values() if isinstance(value, Study)]
        sections[info.name] = getattr(module, "SECTIONS", ())
    return found, sections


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


def _rounded(figure: Figure, measured: Measured, unit: tuple[float, str]) -> tuple[str, str]:
    """A measurement in a unit, to the digits its error supports; and the error, "" if none."""
    if math.isnan(measured.value):
        return "no run gave a value", ""
    scale, suffix = unit
    value = measured.value * scale
    error = None if measured.error is None else measured.error * scale
    sign = "+" if figure.shown.startswith("+") and value >= 0 else ""
    if error is None or not error > 0 or not math.isfinite(error):
        return f"{sign}{_digits(value)}{suffix}", ""
    lead, exponent = f"{error:.1e}".split("e")
    decimals = max(0, (1 if lead[0] in "12" else 0) - int(exponent))
    return f"{sign}{value:,.{decimals}f}{suffix}", f"{error:,.{decimals}f}"


def _says(figure: Figure) -> str:
    """What the page says, or the number its words stand for, to hold against a measurement."""
    kind = "" if figure.kind == "about" else f"{figure.kind} "
    if figure.value is None:
        return f"{kind}{figure.shown}"
    scale, suffix = _unit(figure)
    return f"{kind}{_digits(figure.value * scale)}{suffix}"


def _about(figure: Figure, lacking: str | None) -> str:
    """What the figure is, capitalised; the words its page prints, and a page that lacks them."""
    text = figure.claim[:1].upper() + figure.claim[1:]
    if figure.value is not None:
        text += f' ("{figure.shown}")'
    if lacking and lacking != figure.page:
        text += f" (missing from {lacking})"
    return text


def _wrap(text: str, width: int, rest: str = "") -> str:
    """Lines of the width; a word longer than the width is broken across lines."""
    return textwrap.fill(
        text,
        width,
        subsequent_indent=rest,
        break_long_words=True,
        break_on_hyphens=False,
    ).replace("\xa0", " ")


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]], width: int) -> str:
    """A table as wide as its cells, fitted to the width: the first column wraps first, never
    under 16; then the widest other columns wrap, never under their heading or 8."""
    sizes = [max(map(len, column)) for column in zip(headers, *rows, strict=True)]
    room = width - (3 * len(sizes) + 1)  # the borders and the gaps
    sizes[0] = max(16, min(sizes[0], room - sum(sizes[1:])))
    while sum(sizes) > room:
        narrowable = [i for i in range(1, len(sizes)) if sizes[i] > max(8, len(headers[i]))]
        if not narrowable:
            break
        sizes[max(narrowable, key=sizes.__getitem__)] -= 1

    def line(cells: Sequence[str]) -> str:
        return (
            "| "
            + " | ".join(f"{cell:<{size}}" for cell, size in zip(cells, sizes, strict=True))
            + " |"
        )

    lines = [line(headers), "|" + "|".join("-" * (size + 2) for size in sizes) + "|"]
    for row in rows:
        parts = [
            _wrap(cell, size, rest="  ").split("\n") if len(cell) > size else [cell]
            for cell, size in zip(row, sizes, strict=True)
        ]
        for number in range(max(map(len, parts))):
            lines.append(line([part[number] if number < len(part) else "" for part in parts]))
    return "\n".join(lines)


def _cells(entry: Entry, *, listing: bool) -> tuple[str, ...]:
    """The cells of an entry's row; a run also says what it measured."""
    if entry.kind == "same":
        word = "yes"
    elif entry.kind == "moved" or listing:
        word = "NO"
    else:
        word = "not in docs"
    if listing:
        return entry.claim, entry.says, word
    return entry.claim, entry.says, entry.measured, word


def _show(topic: str, entries: Sequence[Entry], width: int) -> None:
    """Print what a topic declares, one table for each page."""
    pages: dict[str, list[Entry]] = {}
    for entry in entries:
        pages.setdefault(entry.page, []).append(entry)
    for page, rows in pages.items():
        table = _table(LIST_HEAD, [_cells(entry, listing=True) for entry in rows], width)
        print(f"{topic}: {page}\n\n{table}\n", flush=True)


def _answer(
    section: Section,
    done: Sequence[tuple[Study, Sequence[Entry]]],
    runs: int,
    width: int,
) -> None:
    """Print a section from its studies that did not fail; at once, as the next may take hours."""
    if not done:
        return
    rows = []
    got: dict[str, str] = {}
    for one, entries in done:
        for (key, figure), entry in zip(one.figures.items(), entries, strict=True):
            got[key] = entry.got
            if not (figure.tried and figure.right and figure.verdict):
                continue
            if entry.kind == "same":
                word = figure.verdict
            elif entry.kind == "moved":
                word = f"CHANGED, was {entry.says}"
            else:
                word = "not in docs"
            seen = f"{entry.got} ± {entry.noise}" if entry.noise else entry.got
            rows.append((figure.tried, figure.right, seen, word))
    how = section.how.format(runs=f"{runs:,}")
    blocks = [f"{_wrap(section.question, width)}\n{_wrap(how, width)}"]
    if rows:
        blocks.append(_table(ANSWER_HEAD, rows, width))
    # A closing sentence may name a figure of any of the studies.
    if section.closing and len(done) == len(section.studies):
        blocks.append(_wrap(section.closing.format_map(got), width))
    print("\n\n".join(blocks), end="\n\n", flush=True)


def _reason(error: Exception) -> str:
    return f"failed: {type(error).__name__}: {' '.join(str(error).split())}"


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


def _listed(label: str, one: Study, root: Path) -> list[Entry]:
    """Each figure of a study and whether its pages show it; nothing is run."""
    entries = []
    for figure in one.figures.values():
        lacking = _lacking(figure, root)
        kind = "absent" if lacking else "same"
        entries.append(Entry(label, figure.page, _about(figure, lacking), _says(figure), "", kind))
    return entries


def _measure(label: str, one: Study, runs: int, root: Path) -> list[Entry]:
    """Run one study; each figure's entry, once every figure has its measurement."""
    result = one.simulate(runs, np.random.default_rng(one.seed))
    if result.keys() != one.figures.keys():
        raise ValueError(f"returned {sorted(result)} for the figures {sorted(one.figures)}")
    if one.runs != 1 and (bare := [key for key, got in result.items() if got.error is None]):
        raise ValueError(f"no error for {bare}; only an exact sum, with runs=1, has none")
    entries = []
    for key, figure in one.figures.items():
        measured = result[key]
        lacking = _lacking(figure, root)
        kind = "absent" if lacking else verdict(figure, measured, scale=runs / one.runs)
        claim = _about(figure, lacking)
        unit = _unit(figure)
        number, error = _rounded(figure, measured, unit)
        text = f"{number} ± {error}" if error else number
        # A bare share reads as a percentage, and so does "4 of 100" beside a right answer in one.
        share = abs(read(figure.shown)[1] if figure.value is None else figure.value) <= 1
        percent = not unit[1] if figure.right is None else "%" in figure.right
        if share and percent and unit[1] != "%":
            number, error = _rounded(figure, measured, (100.0, "%"))
        noise = error if runs < one.runs else ""
        entries.append(Entry(label, figure.page, claim, _says(figure), text, kind, number, noise))
    return entries


def _summary(entries: Sequence[Entry], failures: int, *, listing: bool) -> list[str]:
    """How many numbers agree with the docs, then one sentence for each kind of problem."""
    tally = Counter(entry.kind for entry in entries)
    total = len(entries)
    lines = []
    if total:
        noun = "number" if total == 1 else "numbers"
        if listing:
            verb = "is in the docs" if total == 1 else "are in the docs"
        else:
            verb = "matches the docs" if total == 1 else "match the docs"
        ok = tally["same"]
        if ok == total:
            lines.append(f"All {total} {noun} {verb}.")
        else:
            lines.append(f"{ok} of {total} {noun} {verb}.")
    if n := tally["moved"]:
        lines.append(f"{n} {'does' if n == 1 else 'do'} not match: {MOVED}.")
    if n := tally["absent"]:
        lines.append(f"{n} {'is' if n == 1 else 'are'} no longer in the docs: {ABSENT}.")
    if failures:
        lines.append(f"{failures} {'study' if failures == 1 else 'studies'} failed.")
    return lines


def _agreed(entries: Sequence[Entry]) -> str:
    pages = list(dict.fromkeys(entry.page for entry in entries))
    more = f" and {len(pages) - 3} more" if len(pages) > 3 else ""
    return f"The docs still print the right numbers ({', '.join(pages[:3])}{more})."


def _number(value: Any, form: str = ".6f") -> str:
    if value is None:
        return "missing"
    if isinstance(value, float):
        return f"{value:{form}}"
    return str(value)


def _value(line: _tools.Line, values: dict[str, Any]) -> str:
    if line.shown in values:
        return _number(values[line.shown])
    flags = [value for name, value in values.items() if name.startswith(f"{line.shown}/")]
    return f"{sum(flags)} of {len(flags)}" if flags else "missing"


def _reference(width: int) -> int:
    """The package's numbers beside those of other tools, for every reference case."""
    report = _tools.check_all()
    table = []
    needs: list[str] = []
    for row in report.rows:
        claim = f"{row.line.method}, {row.line.claim.strip()}"
        if row.failure:
            needs.append(f"{claim}, {row.failure}")
        for miss in row.mismatches:
            needs.append(
                f"{claim}, case {miss.case}, saved {miss.name}: "
                f"theirs {_number(miss.theirs, '.12g')}, ours {_number(miss.ours, '.12g')}"
            )
        same = "NO" if row.mismatches or row.failure else "yes"
        ours = "failed" if row.failure else _value(row.line, row.ours)
        table.append((row.line.claim, row.line.tool, _value(row.line, row.theirs), ours, same))
    needs += report.unplaced
    count = (
        f"All {report.numbers}"
        if report.same == report.numbers
        else f"{report.same} of {report.numbers}"
    )
    footer = (
        f"{count} numbers of {report.cases} cases are the same, to 9 digits. "
        'Each row shows the first case; "yes" counts for all of them. Intervals are 95%. '
        f'"{_tools.FORMULA}" checks our arithmetic, not the method: R worked out our own formula.'
    )
    blocks = [
        _wrap("The same data through Increment and through other tools.", width),
        _table(REFERENCE_HEAD, table, width),
    ]
    if needs:
        blocks.append(
            "Needs a look:\n" + "\n".join(_wrap(line, width, rest="    ") for line in needs)
        )
    blocks.append(_wrap(footer, width))
    print("\n\n".join(blocks))
    return 1 if needs else 0


class Ran(NamedTuple):
    entries: list[Entry]
    failures: list[tuple[str, str]]  # each failed study, with its reason
    quick: bool  # whether a study ran at fewer runs than its own


def _topic_run(
    name: str,
    studies: Sequence[Study],
    sections: Sequence[Section],
    given: int | None,
    root: Path,
    width: int,
) -> Ran:
    """Run a topic section by section; `given` replaces each study's own number of runs."""
    entries: list[Entry] = []
    failures: list[tuple[str, str]] = []
    quick = False
    # A study in no section is still run and held to its page.
    loose = tuple(one for one in studies if not any(one in s.studies for s in sections))
    for section, members in [*((s, s.studies) for s in sections), (None, loose)]:
        done: list[tuple[Study, list[Entry]]] = []
        sizes: list[int] = []
        for one in members:
            label = f"{name}.{one.name}"
            runs = one.runs if given is None else given
            quick |= runs < one.runs
            if one.runs > 1:
                sizes.append(runs)
            title = _title(one, runs)
            print(f"running {label}, {title} ...", end="", file=sys.stderr, flush=True)
            start = time.perf_counter()
            try:
                measured = _measure(label, one, runs, root)
                done.append((one, measured))
                entries += measured
            except Exception as error:
                failures.append((label, _reason(error)))
            if sys.stderr.isatty():
                print("\r\x1b[K", end="", file=sys.stderr, flush=True)
            else:
                print(f" {_took(time.perf_counter() - start)}", file=sys.stderr, flush=True)
        if section is not None:
            # The fewest any of its simulations had, so that no more is claimed.
            _answer(section, done, min(sizes, default=1), width)
    return Ran(entries, failures, quick)


def _report(
    entries: Sequence[Entry],
    failures: Sequence[tuple[str, str]],
    *,
    quick: bool,
    listing: bool,
    width: int,
) -> int:
    """The last lines, once for all topics; 1 if anything needs a look."""
    headers = LIST_HEAD if listing else RUN_HEAD
    needs: list[tuple[str, ...]] = []
    for entry in entries:
        if entry.kind != "same":
            claim, *cells = _cells(entry, listing=listing)
            needs.append((f"{entry.study}: {claim}", *cells))
    needs += [(f"{label}: {reason}", *([""] * (len(headers) - 1))) for label, reason in failures]
    if entries and not needs and not listing:
        summary = [_agreed(entries)]
    else:
        summary = _summary(entries, len(failures), listing=listing)
    printed = ["\n".join(_wrap(line, width) for line in summary)] if summary else []
    if needs:
        printed.append("Needs a look:\n" + _table(headers, needs, width))
    notes: list[str] = []
    if any("±" in cell for row in needs for cell in row[1:]):
        notes.append(NOISE)
    if quick:
        notes.append(QUICK)
    if notes:
        note = "\n".join(_wrap(line, width) for line in notes)
        if needs or not printed:
            printed.append(note)
        else:
            printed[-1] += f"\n{note}"
    if printed:
        print("\n\n".join(printed))
    return 1 if needs else 0


def main(
    argv: Sequence[str] | None = None,
    studies: Mapping[str, Sequence[Study] | Exception] | None = None,
    root: Path = ROOT,
    sections: Mapping[str, Sequence[Section]] | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m validation", description=__doc__)
    parser.add_argument(
        "names",
        nargs="*",
        type=_topic,
        help="the studies to run, 'all' for every one; with none, the reference table",
    )
    parser.add_argument("--list", action="store_true", help="print every figure; run nothing")
    parser.add_argument("--runs", type=_runs, help="replace each study's own number of runs")
    args = parser.parse_args(argv)
    if args.runs is not None and not args.names:
        parser.error("--runs needs a study name: the reference table simulates nothing")
    width = max(60, shutil.get_terminal_size((80, 24)).columns)
    if not args.names and not args.list:
        return _reference(width)
    if studies is None:
        studies, sections = _found()
    sections = sections or {}
    if unknown := [name for name in args.names if name != "all" and name not in studies]:
        parser.error(f"no study named {', '.join(unknown)}; known: {', '.join(sorted(studies))}")
    names = list(studies) if "all" in args.names or not args.names else args.names
    entries: list[Entry] = []
    failures: list[tuple[str, str]] = []  # each failed study, with its reason
    quick = False  # whether a study ran at fewer runs than its own
    for name in names:
        found = studies[name]
        if isinstance(found, Exception):
            failures.append((name, _reason(found)))
            continue
        if args.list:
            listed = [e for one in found for e in _listed(f"{name}.{one.name}", one, root)]
            entries += listed
            _show(name, listed, width)
            continue
        ran = _topic_run(name, found, sections.get(name, ()), args.runs, root, width)
        entries += ran.entries
        failures += ran.failures
        quick |= ran.quick
    return _report(entries, failures, quick=quick, listing=args.list, width=width)


if __name__ == "__main__":
    sys.exit(main())
