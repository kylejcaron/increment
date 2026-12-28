"""The drawings, as SVG inside the page: an interval beside its row, and lines over days.

A drawing repeats what a table beside it says, so it is hidden from a screen reader.
"""

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from statistics import quantiles
from typing import NamedTuple

from increment.dashboard.markup import Html, h

WIDE, TALL = 420, 190  # of a chart over days, in the units of its own drawing
LEFT, RIGHT, TOP, BOTTOM = 58, 12, 10, 24  # room around the lines
BAR, HALF = 200, 12  # the width of an interval's drawing, and half its height
STEPS = (1.0, 2.0, 2.5, 5.0, 10.0)  # a tick is a round number of these times a power of ten


class Line(NamedTuple):
    """One value over days, with the interval around it; None leaves a gap."""

    name: str
    tone: str  # the class that colours it
    points: Sequence[tuple[float | None, float | None, float | None]]  # value, lower, upper


@dataclass(frozen=True, slots=True)
class Frame:
    """Where values lie on a drawing `size` long, from `low` to `high`."""

    low: float
    high: float
    size: float

    def at(self, value: float) -> float:
        share = (value - self.low) / (self.high - self.low)
        return round(self.size * min(max(share, 0.0), 1.0), 1)

    def cuts(self, value: float) -> bool:
        return not self.low <= value <= self.high


def around(values: Iterable[float], size: float, *, keep: Sequence[float] = ()) -> Frame:
    """The frame that holds the values and those to `keep`.

    One far beyond the rest is cut at the edge (Tukey's fences, 1.5 times the middle half's width
    beyond it), so that it does not flatten the others.
    """
    held = [one for one in values if one is not None and math.isfinite(one)]
    if len(held) >= 4:
        first, _, third = quantiles(held, n=4, method="inclusive")
        reach = 1.5 * (third - first)
        inside = [one for one in held if first - reach <= one <= third + reach]
        held = inside if reach else held
    held += keep
    low, high = min(held, default=-1.0), max(held, default=1.0)
    room = 0.08 * (high - low) or 0.5 * abs(low) or 1.0
    return Frame(low - room, high + room, size)


def ticks(frame: Frame, most: int = 4) -> list[float]:
    """Round numbers inside a frame, at most five."""
    least = (frame.high - frame.low) / most
    power = 10.0 ** math.floor(math.log10(least))
    step = next(one * power for one in STEPS if one * power >= least * (1.0 - 1e-9))
    first, last = math.ceil(frame.low / step), math.floor(frame.high / step)
    return [one * step for one in range(first, last + 1)]


def bar(
    frame: Frame,
    ends: tuple[float | None, float | None],
    point: float | None,
    *,
    null: float,
    tone: str,
) -> Html | None:
    """An interval against no change and the margin; an arrow where it goes on beyond the edge."""
    if (point, *ends) == (None, None, None):
        return None
    marks = [_upright(frame.at(0.0), "zero")]
    if null:
        marks.append(_upright(frame.at(null), "margin"))
    if ends != (None, None):
        lower, upper = (
            edge if end is None else end
            for end, edge in zip(ends, (-math.inf, math.inf), strict=True)
        )
        left, right = frame.at(lower), frame.at(upper)
        marks.append(h("line", x1=left, x2=right, y1=HALF, y2=HALF, class_="bar"))
        for end, place, way in ((lower, left, 1), (upper, right, -1)):
            if frame.cuts(end):
                tip = f"M{place} {HALF}l{7 * way} -5v10z"
                marks.append(h("path", d=tip, class_="tip"))
    if point is not None and not frame.cuts(point):
        marks.append(h("circle", cx=frame.at(point), cy=HALF, r=4))
    box = f"0 0 {BAR} {2 * HALF}"
    return h("svg", *marks, viewBox=box, class_=f"forest {tone}", aria_hidden="true")


def _upright(x: float, kind: str) -> Html:
    return h("line", x1=x, x2=x, y1=0, y2=2 * HALF, class_=kind)


def over_days(
    days: Sequence[object],
    lines: Sequence[Line],
    text: Callable[..., str],
    *,
    across: Sequence[tuple[float, str]] = (),
) -> tuple[Html, int]:
    """Lines with their intervals over days, and how many numbers lie beyond the edge.

    `across` are level lines with the class of each. `text` writes a number of the upright axis.
    """
    numbers = [one for line in lines for point in line.points for one in point if one is not None]
    frame = around(numbers, TALL - TOP - BOTTOM, keep=[level for level, _ in across])
    along = _along(days)
    marks = [*_upright_axis(frame, text), *_day_axis(days, along)]
    for level, kind in across:
        y = _y(frame, level)
        marks.append(h("line", x1=LEFT, x2=WIDE - RIGHT, y1=y, y2=y, class_=kind))
    for line in lines:
        marks += _drawn(frame, along, line)
    drawing = h("svg", *marks, viewBox=f"0 0 {WIDE} {TALL}", class_="days", aria_hidden="true")
    return drawing, sum(map(frame.cuts, numbers))


def _y(frame: Frame, value: float) -> float:
    return TALL - BOTTOM - frame.at(value)


def _along(days: Sequence[object]) -> list[float]:
    """Where each day lies: dates and numbers by their distance, labels one after another."""
    if all(isinstance(day, date) for day in days):
        places = [float(day.toordinal()) for day in days]
    elif all(isinstance(day, int | float) for day in days):
        places = [float(day) for day in days]
    else:
        places = [float(at) for at in range(len(days))]
    first, length = places[0], (places[-1] - places[0]) or 1.0
    inner = WIDE - LEFT - RIGHT - 12
    return [round(LEFT + 6 + inner * (place - first) / length, 1) for place in places]


def _drawn(frame: Frame, along: Sequence[float], line: Line) -> list[Html]:
    """The band, the line and a dot for each day; a day without a value breaks the line."""
    runs: list[list[tuple[float, tuple]]] = [[]]
    for x, point in zip(along, line.points, strict=True):
        if point[0] is None:
            runs.append([])
        else:
            runs[-1].append((x, point))
    found = []
    for run in runs:
        held = [(x, lower, upper) for x, (_, lower, upper) in run if None not in (lower, upper)]
        if len(held) > 1:
            above = [f"{x} {_y(frame, upper)}" for x, _, upper in held]
            below = [f"{x} {_y(frame, lower)}" for x, lower, _ in reversed(held)]
            found.append(h("path", d=f"M{'L'.join(above + below)}z", class_=f"band {line.tone}"))
        if run:
            path = "L".join(f"{x} {_y(frame, value)}" for x, (value, _, _) in run)
            found.append(h("path", d=f"M{path}", class_=f"line {line.tone}"))
        found += [
            h("circle", cx=x, cy=_y(frame, value), r=2.5, class_=line.tone)
            for x, (value, _, _) in run
            if not frame.cuts(value)
        ]
        found += [  # a lone day has no band to show its interval
            h(
                "line",
                x1=x,
                x2=x,
                y1=_y(frame, lower),
                y2=_y(frame, upper),
                class_=f"line {line.tone}",
            )
            for x, lower, upper in held
            if len(held) == 1
        ]
    return found


def _upright_axis(frame: Frame, text: Callable[..., str]) -> list[Html]:
    levels = ticks(frame)
    step = levels[1] - levels[0] if len(levels) > 1 else abs(levels[0]) if levels else 1.0
    found = []
    for level in levels:
        y = _y(frame, level)
        found.append(h("line", x1=LEFT, x2=WIDE - RIGHT, y1=y, y2=y, class_="grid"))
        found.append(h("text", text(level, step), x=LEFT - 6, y=y + 4, class_="up"))
    return found


def _day_axis(days: Sequence[object], along: Sequence[float]) -> list[Html]:
    """The first day, the last, and up to two between them."""
    last = len(days) - 1
    shown = sorted({0, last, *((last // 3, 2 * last // 3) if last > 5 else ())})
    found = []
    for at in shown:
        name = f"{days[at]:%b} {days[at].day}" if isinstance(days[at], date) else str(days[at])
        side = "start" if at == 0 else "end" if at == last else "middle"
        found.append(h("text", name, x=along[at], y=TALL - 6, text_anchor=side))
    return found
