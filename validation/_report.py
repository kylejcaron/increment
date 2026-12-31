"""A figure of a page, a measured value, and the rule that compares them."""

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np

Kind = Literal["about", "at most", "at least"]

_NUMBER = r"[+\-−]?\d(?:[\d,]*\d)?(?:\.\d+)?"
_SHOWN = re.compile(
    rf"(?:(?P<low>{_NUMBER})%? to )?(?P<high>{_NUMBER})(?:(?P<percent>%)| of (?P<of>{_NUMBER}))?"
)


class Measured(NamedTuple):
    value: float
    error: float | None = None  # the simulation's standard error; None for an exact sum


@dataclass(frozen=True)
class Figure:
    page: str  # "docs/guides/caps.md"
    claim: str  # a few words
    shown: str  # the text as the page prints it: "9.8%"
    kind: Kind = "about"
    near: str | None = None  # words of the figure's own line, where the page repeats the text
    also: tuple[str | tuple[str, str], ...] = ()  # other pages that print it; (page, near)
    value: float | None = None  # only where `shown` is no number
    rounding: float | None = None
    # Its row for a reader who has not seen the page: all three, or no row.
    tried: str | None = None  # the situation, then the question
    right: str | None = None  # what a correct method gives: "5%", "5% or less"
    verdict: str | None = None  # our reading of it at full size: "right", "a little low"

    def __post_init__(self) -> None:
        row = (self.tried, self.right, self.verdict)
        if any(row) and not all(row):
            raise ValueError(f"{self.claim!r}: give tried=, right= and verdict=, or none of them")


def _number(text: str) -> float:
    return float(text.replace(",", "").replace("−", "-"))


def read(shown: str) -> tuple[float, float, float]:
    """The low and high of a figure as printed, and half a unit of its last digit."""
    match = _SHOWN.fullmatch(shown)
    if match is None:
        raise ValueError(f"{shown!r} is no number; give the figure's value= and rounding=")
    divisor = 100.0 if match["percent"] else _number(match["of"]) if match["of"] else 1.0
    high = match["high"]
    low = match["low"] or high
    half = 0.5 * 10.0 ** -len(high.partition(".")[2])
    return _number(low) / divisor, _number(high) / divisor, half / divisor


def share(hits: int, runs: int) -> Measured:
    """A share of the runs, with an error that is never zero; of no runs NaN, which is `moved`."""
    if runs == 0:
        return Measured(math.nan, math.nan)
    p = (hits + 2) / (runs + 4)
    return Measured(hits / runs, math.sqrt(p * (1 - p) / (runs + 4)))


def held(rows: Iterable[object], on: str, truth: float = 0.0) -> Measured:
    """How often the interval on "diff", "lift", ... holds the truth, among rows that show one."""
    ends = [(getattr(row, f"{on}_lower"), getattr(row, f"{on}_upper")) for row in rows]
    shown = [low <= truth <= high for low, high in ends if low is not None and high is not None]
    return share(sum(shown), len(shown))


def average(values: Sequence[float]) -> Measured:
    """The mean of one value per run, with its standard error."""
    error = np.std(values, ddof=1) / math.sqrt(len(values))
    return Measured(float(np.mean(values)), float(error))


def verdict(figure: Figure, measured: Measured, scale: float = 1.0) -> Literal["same", "moved"]:
    """Whether a measurement agrees with the figure; `scale` is its runs over the page's.

    The page's figure is a draw too, so the difference has the error times `sqrt(1 + scale)`.
    Why 3.5: that is five errors at the page's own size, and some hundred unchanged figures
    then all read `same` about 19 times in 20.
    """
    given = figure.value
    low, high, half = read(figure.shown) if given is None else (given, given, 0.0)
    rounding = figure.rounding
    if rounding is None:
        rounding = half if figure.kind == "about" else 0.0  # a bound is the claim itself
    allowed = 3.5 * (measured.error or 0.0) * math.sqrt(1 + scale) + rounding + 1e-12
    above = figure.kind == "at most" or measured.value >= low - allowed
    below = figure.kind == "at least" or measured.value <= high + allowed
    return "same" if above and below else "moved"


Simulate = Callable[[int, np.random.Generator], Mapping[str, Measured]]


@dataclass(frozen=True)
class Study:
    name: str
    runs: int
    seed: int
    figures: Mapping[str, Figure]
    simulate: Simulate


def study(
    *, runs: int, figures: Mapping[str, Figure], seed: int = 0
) -> Callable[[Simulate], Study]:
    """Declare a simulation, its own size and the figures it measures."""
    return lambda f: Study(f.__name__, runs, seed, figures, f)  # ty: ignore[missing-attribute]


@dataclass(frozen=True)
class Section:
    """One question of a topic, and the studies whose figures answer it."""

    question: str  # "Caps: is a result still right when extreme values are cut off?"
    how: str  # what was made up and what was done; "{runs}" is filled in
    studies: tuple[Study, ...]
    closing: str = ""  # under the table; "{found capped}" is that figure as measured; also "{runs}"
