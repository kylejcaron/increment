"""The numbers and sentences of the page: how a row of a result reads in words."""

import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import increment as incr

if TYPE_CHECKING:
    from increment.result import ResultRow

TONES = {"better": "good", "no_worse": "good", "worse": "bad", "higher": "found", "lower": "found"}
# Reasons about the arms' sizes; they are said once, by the health section.
ARM_SIZES = ("allocation_mismatch", "trigger_mismatch")
# Reasons that make a plan harmful, not merely unsettled.
HARM = {"primary_worse", "guardrail_worse", *ARM_SIZES}
ALLOCATION = {
    "consistent": ("✓ Allocation check passed", "good"),
    "mismatch": ("Allocation mismatch", "bad"),
}
ALLOCATION_OPEN = ("Allocation not checked", "open")
NO_MARGIN = ("uptake", "late")  # a margin is about the effect of assignment
ESTIMANDS = {
    "itt": "effect of the encouragement",
    "uptake": "uptake",
    "late": "effect on those it moved",
    "unadjusted": "units chose their arm, and nothing is adjusted for",
}
HUGE, TINY = 1e15, 1e-4  # beyond these a number is written with a power of ten


@dataclass(frozen=True, slots=True)
class Format:
    """How the numbers of one kind are written."""

    factor: float = 1.0
    before: str = ""
    after: str = ""
    decimals: int | None = None  # None: four significant digits

    def text(self, value: float | None, *, signed: bool = False, digits: int | None = None) -> str:
        """The number, with a real minus sign; a dash when there is none."""
        if value is None:
            return "–"
        size = abs(value) * self.factor
        sign = "−" if value < 0 else "+" if signed and value > 0 else ""
        return f"{sign}{self.before}{self._digits(size, digits)}{self.after}"

    def _digits(self, size: float, digits: int | None) -> str:
        if digits is not None and size < HUGE:
            return f"{size:,.{digits}f}"
        if size == 0:
            return "0" if self.decimals is None else f"{0:.{self.decimals}f}"
        if size >= HUGE:
            return f"{size:.3g}"
        if self.decimals is not None:
            small = size < 10.0**-self.decimals  # rounded it would read as nothing
            return f"{size:.2g}" if small else f"{size:,.{self.decimals}f}"
        if size < TINY:
            return f"{size:.3g}"
        return f"{size:,.0f}" if size >= 1000 else f"{size:.4g}"


PLAIN = Format()
PERCENT = Format(100.0, after="%", decimals=1)
# Percentage points: a difference of two shares.
POINTS = Format(100.0, after="\u00a0pp", decimals=2)


def count(units: int | None) -> str:
    """A whole number with its thousands apart."""
    return "–" if units is None else f"{units:,}"


def confidence(level: float) -> str:
    """A confidence as a percentage that never reads 100% unless it is."""
    for digits in range(2, 16):
        text = f"{100.0 * level:.{digits}f}".rstrip("0").rstrip(".")
        if text not in ("0", "100") or level in (0.0, 1.0):
            break
    return f"{text}%"


def p_text(p: float | None) -> str | None:
    """A p-value to three digits, or None."""
    return None if p is None else f"{p:.3g}"


def of_symbol(symbol: str) -> Format:
    """The format a symbol asks for: `$` before the number, `%` for a share, else a word after it."""
    if symbol == "%":
        return PERCENT
    if all(unicodedata.category(one) == "Sc" for one in symbol):
        return Format(before=symbol, decimals=2)
    return Format(after=f"\u00a0{symbol}")


class Words:
    """The words for the rows of one experiment, from what it declared."""

    def __init__(self, metrics: Mapping[str, incr.Metric], symbols: Mapping[str, str]) -> None:
        self.metrics, self.symbols = metrics, symbols

    def value_format(self, name: str | None) -> Format:
        """Of an arm's value of a metric. A row about no metric is of uptake, a share."""
        metric = self.metrics.get(name)
        if metric is None or metric.kind == "conversion":
            return PERCENT
        return of_symbol(self.symbols[name]) if name in self.symbols else PLAIN

    def effect_format(self, name: str | None, scale: str) -> Format:
        """Of an effect: a lift in percent, a difference as the values are."""
        if scale == "lift":
            return PERCENT
        found = self.value_format(name) if scale == "diff" else PLAIN
        return POINTS if found is PERCENT else found

    def effect(self, row: "ResultRow") -> str:
        return self.effect_format(row.metric, row.scale).text(row.effect, signed=True)

    def name(self, row: "ResultRow") -> str:
        """What a row is of: its metric, and which effect where a metric has two."""
        effect = ESTIMANDS[row.estimand] if row.estimand in ("itt", "late") else None
        return ", ".join(filter(None, [row.metric or "Uptake", effect]))

    def margin(self, row: "ResultRow") -> str | None:
        """What a row's metric may lose, or None when no loss was declared for such a row."""
        name, metric = row.metric, self.metrics.get(row.metric)
        if metric is None or row.estimand in NO_MARGIN:
            return None
        if (metric.margin_lift, metric.margin_diff) == (None, None):
            return None
        scale = "diff" if metric.margin_lift is None else "lift"
        size = metric.margin_diff if metric.margin_lift is None else metric.margin_lift
        way = "fall" if metric.better == "higher" else "rise"
        relative = " of control's value" if scale == "lift" else ""
        return f"may {way} by at most {self.effect_format(name, scale).text(size)}{relative}"

    def tone(self, row: "ResultRow") -> str:
        """The class that colours a row; one that did harm is bad whatever its label."""
        return "bad" if self.adverse(row) else TONES.get(row.finding, "open")

    def null(self, row: "ResultRow") -> float:
        """The effect a row was tested against, on the scale it is shown on."""
        metric = self.metrics.get(row.metric)
        size = metric and getattr(metric, f"margin_{row.scale}", None)
        if not size or row.estimand in NO_MARGIN:
            return 0.0
        return -size if metric.better == "higher" else size

    def adverse(self, row: "ResultRow") -> bool:
        """Whether the whole interval lies on the bad side of what was tested, and the test, which
        looked at the other side or at several results together, did not call it worse.
        """
        metric = self.metrics.get(row.metric)
        if metric is None or metric.better is None or row.finding == "worse":
            return False
        end = row.effect_upper if metric.better == "higher" else row.effect_lower
        if end is None:
            return False
        null = self.null(row)
        return end < null if metric.better == "higher" else end > null

    def reason(self, row: "ResultRow") -> str | None:
        """Why a number of the row is missing."""
        return row.reason and explained(row.reason)


def explained(code: str) -> str:
    """What a code means; a statistic of your own may say why in its own words."""
    try:
        return incr.explain(code)
    except incr.InvalidArgument:
        return code


def listing(words: Iterable[object]) -> str:
    """`a`, `a and b`, `a, b and c`."""
    *first, last = map(str, words)
    return f"{', '.join(first)} and {last}" if first else last
