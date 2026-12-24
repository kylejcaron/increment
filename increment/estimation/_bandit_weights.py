"""Each arm's chance of being the right pick, from summaries of its results so far."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from types import ModuleType

    import numpy as np
    from numpy.typing import NDArray

    _Array = NDArray[np.float64]
    _Curve = Callable[[_Array | float], _Array]

_GRID = 4000
# Quantile calls stay above 0; the grid itself stays below 1.
_LOWEST = 1e-300
# The results an arm needs on a number metric before it is judged on its own results alone.
_OWN_RESULTS = 10


@dataclass(frozen=True, slots=True)
class NumberSummary:
    """One arm's results on a metric that is a number per unit."""

    n: int
    mean: float  # 0.0 when n is 0
    sd: float | None  # None when n is below 2


@dataclass(frozen=True, slots=True)
class RateSummary:
    """One arm's results on a metric that is yes or no per unit."""

    n: int
    successes: int


@dataclass(frozen=True, slots=True)
class _TrueAverage:
    """What one arm's true average could be, given its results."""

    cdf: _Curve  # chance of being at or below a value
    sf: _Curve  # chance of being above a value, computed directly
    ppf: _Curve  # value with a given chance of being at or below it
    isf: _Curve  # value with a given chance of being above it


def _rate_averages(
    summaries: Sequence[RateSummary], bar_value: float | None, special: ModuleType
) -> list[_TrueAverage]:
    """Beta distributions that start from one imaginary result.

    For the bar's metric it sits at the bar. For the main metric it is half a
    success and half a failure.
    """
    c = 0.5 if bar_value is None else bar_value

    def beta(a: float, b: float) -> _TrueAverage:
        return _TrueAverage(
            cdf=lambda x: special.betainc(a, b, x),
            sf=lambda x: special.betaincc(a, b, x),
            ppf=lambda u: special.betaincinv(a, b, u),
            isf=lambda u: special.betainccinv(a, b, u),
        )

    return [
        beta(c + summary.successes, 1.0 - c + summary.n - summary.successes)
        for summary in summaries
    ]


def _rounding(n: int, size: float) -> float:
    """Return the worst rounding error a mean of ``n`` values of this size can carry."""
    return min(n * sys.float_info.epsilon, 1e-6) * size


def _number_start(
    summaries: Sequence[NumberSummary], bar_value: float | None
) -> tuple[float, float, Sequence[NumberSummary]]:
    """Return where the imaginary result sits, the spread of all results together, and the arms.

    The arms come back as the rule reads them: unchanged, unless the metric is flat.
    """
    observed = [summary for summary in summaries if summary.n]
    total = sum(summary.n for summary in observed)
    if not total:
        return (0.0 if bar_value is None else bar_value), 1.0, summaries
    # Centred on one arm's mean, so a large common offset does not cost precision.
    anchor = observed[0].mean
    average = anchor + sum(s.n * (s.mean - anchor) for s in observed) / total
    c = average if bar_value is None else bar_value
    squares = sum(
        (0.0 if s.sd is None else (s.n - 1) * s.sd**2) + s.n * (s.mean - average) ** 2
        for s in observed
    )
    # A mean of identical values carries rounding error. Spread within it is not real spread.
    tolerance = _rounding(total, max(abs(s.mean) for s in observed))
    if total >= 2 and squares > (total - 1) * tolerance**2:
        return c, squares / (total - 1), summaries
    # The metric is flat: every arm sits at one level, so arms with the same count are equal, and
    # the distance to the start is the only scale there is. The level is the average, or the start
    # itself when the two differ only by rounding.
    gap = average - c
    at_start = abs(gap) <= tolerance
    level = c if at_start else average
    flat = [
        NumberSummary(n=s.n, mean=level, sd=None if s.sd is None else 0.0) if s.n else s
        for s in summaries
    ]
    return c, 1.0 if at_start else gap**2, flat


def _number_averages(
    summaries: Sequence[NumberSummary], bar_value: float | None, special: ModuleType
) -> tuple[list[_TrueAverage], Sequence[NumberSummary]]:
    """Student-t distributions, and the arms as read.

    An arm with ``_OWN_RESULTS`` results or more is judged on its own mean and
    sd. One with fewer starts from one imaginary result at ``c`` with the
    spread of all results together.
    """
    c, v, summaries = _number_start(summaries, bar_value)

    def student_t(summary: NumberSummary) -> _TrueAverage:
        n = summary.n
        if n >= _OWN_RESULTS:
            df = n - 1
            centre = summary.mean
            # The floor keeps an arm whose results are all equal from having no width at all.
            scale = max(summary.sd or 0.0, 1e-6 * math.sqrt(v)) / math.sqrt(n)
            # A mean of ``n`` values is only known to within its rounding error.
            scale = max(scale, _rounding(n, abs(centre)))
        else:
            df = n + 2
            offset = summary.mean - c
            own_spread = 0.0 if summary.sd is None else (n - 1) * summary.sd**2 / 2.0
            centre = c + n * offset / (n + 1)
            scale = math.sqrt(
                (v + own_spread + n * offset**2 / (2.0 * (n + 1))) / ((1.0 + n / 2.0) * (n + 1))
            )
        return _TrueAverage(
            cdf=lambda x: special.stdtr(df, (x - centre) / scale),
            sf=lambda x: special.stdtr(df, -(x - centre) / scale),
            ppf=lambda u: centre + scale * special.stdtrit(df, u),
            isf=lambda u: centre - scale * special.stdtrit(df, u),
        )

    return [student_t(summary) for summary in summaries], summaries


def _true_averages(
    summaries: Sequence[NumberSummary] | Sequence[RateSummary],
    bar_value: float | None,
    special: ModuleType,
) -> tuple[list[_TrueAverage], Sequence[NumberSummary] | Sequence[RateSummary]]:
    """Return each arm's distribution and its results as the rule reads them.

    The start is ``bar_value`` for the bar's metric.
    """
    if isinstance(summaries[0], RateSummary):
        rates = cast("Sequence[RateSummary]", summaries)
        return _rate_averages(rates, bar_value, special), rates
    return _number_averages(cast("Sequence[NumberSummary]", summaries), bar_value, special)


def _shares(right: _Array, results: Sequence[object]) -> tuple[float, ...]:
    """Divide by the total, after giving arms with the same results the same value.

    Each arm multiplies the others in a different order, so equal arms would
    otherwise differ in the last bits and could not tie exactly.
    """
    first: dict[object, int] = {}
    shared = right[[first.setdefault(result, k) for k, result in enumerate(results)]]
    return tuple((shared / shared.sum()).tolist())


def bandit_chances(
    main: Sequence[NumberSummary] | Sequence[RateSummary],
    *,
    lower_is_better: bool,
    bar: Sequence[NumberSummary] | Sequence[RateSummary] | None = None,
    bar_value: float | None = None,
    bar_at_least: bool = True,
) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
    """Return each arm's chance of being the right pick and, with a bar, of clearing it.

    The right pick is the best arm on the main metric among those whose true
    average clears the bar, or the best on the bar's metric when none does.
    The integrals use a fixed grid, so equal inputs give equal chances.

    ``main`` and ``bar`` hold two or more arms in the same order, each of one
    type, and ``bar_value`` is given exactly when ``bar`` is. The chances of
    being the right pick total 1; neither result is rounded.
    """
    import numpy as np
    from scipy import special

    count = len(main)
    grid = (np.arange(_GRID) + 0.5) / _GRID
    # Arms tie on their results as the rule reads them, not as given.
    averages, main = _true_averages(main, None, special)
    results: Sequence[object] = main
    play, miss = [1.0] * count, [0.0] * count
    on_bar = None
    if bar is not None and bar_value is not None:
        on_bar, bar = _true_averages(bar, bar_value, special)
        results = list(zip(main, bar, strict=True))
        above = [float(arm.sf(bar_value)) for arm in on_bar]
        below = [float(arm.cdf(bar_value)) for arm in on_bar]
        play, miss = (above, below) if bar_at_least else (below, above)

    # In play and best on the main metric.
    right = np.zeros(count)
    for k, own in enumerate(averages):
        x = own.ppf(grid)
        product = np.ones(_GRID)
        for j, other in enumerate(averages):
            if j != k:
                # The chance that arm j is not both in play and better, with no subtraction from one.
                worse = other.sf(x) if lower_is_better else other.cdf(x)
                product *= miss[j] + play[j] * worse
        right[k] = play[k] * product.mean()
    if on_bar is None:
        return _shares(right, results), None

    # Nobody in play: the arm closest to clearing, over the side of the bar that misses.
    fallback = np.zeros(count)
    for k, own in enumerate(on_bar):
        inside = np.maximum(grid * miss[k], _LOWEST)
        q = own.ppf(inside) if bar_at_least else own.isf(inside)
        product = np.ones(_GRID)
        for j, other in enumerate(on_bar):
            if j != k:
                product *= other.cdf(q) if bar_at_least else other.sf(q)
        fallback[k] = miss[k] * product.mean()
    if fallback.sum() > 0.0:
        right += math.prod(miss) * fallback / fallback.sum()
    return _shares(right, results), tuple(play)
