"""The finite-sample test of two conversion rates that may be read at every look.

The chance a Beta prior gave the counts, over the best chance any rates within the null give them, is
on average at most 1 at every look when the null holds, so it ever reaches 1 / level with chance at
most the level. Section numbers are those of docs/development/methods/sequential.md.
"""

import math
from collections.abc import Callable
from fractions import Fraction

from scipy import special

from increment.cells import Test
from increment.numerics import down, up
from increment.sequential.boundary import LiftBounds

WEIGHT = 10.0  # units' worth of trust in the rate a user expects (§12.4)
WIDTH = 1e-8  # of the bracket around an end, on the ratio of the rates


class SeenCounts:
    """Successes and units of control and treatment, each with a unit or more."""

    def __init__(
        self, control: tuple[int, int], treatment: tuple[int, int], expected: float | None
    ) -> None:
        (self.x_c, self.n_c), (self.x_t, self.n_t) = control, treatment
        a, b = (1.0, 1.0) if expected is None else (WEIGHT * expected, WEIGHT * (1.0 - expected))
        self.log_predicted = float(
            special.betaln(a + self.x_c, b + self.n_c - self.x_c)
            + special.betaln(a + self.x_t, b + self.n_t - self.x_t)
            - 2.0 * special.betaln(a, b)
        )

    @property
    def lift(self) -> Fraction | None:
        """The estimate; None without a conversion in control."""
        return Fraction(self.x_t * self.n_c, self.n_t * self.x_c) - 1 if self.x_c else None

    def _log_best(self, ratio: float, side: str) -> float:
        """The largest log chance of the counts under a null: treatment's rate is `ratio` times
        control's, or with a side is not beyond that (§2.4).
        """
        x, lost_c, lost_t = self.x_c + self.x_t, self.n_c - self.x_c, self.n_t - self.x_t
        beyond = self.x_t * self.n_c - ratio * self.x_c * self.n_t
        if (side == "greater" and beyond <= 0) or (side == "less" and beyond >= 0):
            one, other = self.x_c / self.n_c, self.x_t / self.n_t  # the observed rates are allowed
        else:  # the smaller root of a quadratic, in the form without cancellation
            b = x * (1.0 + ratio) + ratio * lost_t + lost_c
            square = b * b - 4.0 * x * ratio * (self.n_c + self.n_t)
            one = min(2.0 * x / (b + math.sqrt(max(square, 0.0))), 1.0)
            other = min(ratio * one, 1.0) if one else 0.0  # the ratio may have passed the floats
        return float(
            special.xlogy(self.x_c, one)
            + special.xlog1py(lost_c, -one)
            + special.xlogy(self.x_t, other)
            + special.xlog1py(lost_t, -other)
        )

    def log_e(self, test: Test) -> float:
        """The evidence against the null; infinite when the null cannot give these counts."""
        return self.log_predicted - self._log_best(1.0 + test.null, test.side)

    def spent(self, test: Test) -> float:
        """The level a test's set is cut at: one minus the confidence its row reads.

        Both ends of a two-sided set spend the whole level: at the true ratio one and the same
        process bounds both (§2.4).
        """
        return test.level

    def cut(self, test: Test) -> LiftBounds:
        """The lifts not ruled out at the level of a test, and its verdict."""
        needed = -math.log(self.spent(test))
        side = test.side if test.opens else "two-sided"  # only a selected row opens an end
        lower, upper = None if side == "less" else -1.0, None  # an end not looked for is open
        if side != "less" and self.x_t:
            lower = down(Fraction(self._end(needed, "greater")) - 1)
        if side != "greater" and self.x_c:
            end = self._end(needed, "less")
            upper = up(Fraction(end) - 1) if end < math.inf else None
        pieces = ((lower, upper),)
        if self.log_e(test) < needed:
            return LiftBounds(pieces, False)
        above = self.lift is None or self.lift > test.null
        return LiftBounds(pieces, True, "higher" if above else "lower")

    def _end(self, needed: float, side: str) -> float:
        """The ratio nearest the estimate that is ruled out as too low ("greater") or too high."""

        def beyond(ratio: float) -> bool:
            """Whether a ratio lies above the end."""
            ruled_out = self.log_predicted - self._log_best(ratio, side) >= needed
            return ruled_out == (side == "less")

        start = 1.0 if self.lift is None else max(1.0, float(self.lift + 1))
        low, high = _bracket(beyond, start)
        return low if side == "greater" else high


def _bracket(beyond: Callable[[float], bool], start: float) -> tuple[float, float]:
    """Two ratios at most WIDTH apart, or neighbouring floats, with an end between them."""
    low, high = 0.0, start
    while not beyond(high):
        low, high = high, 2.0 * high
    while high - low > WIDTH and low < (middle := (low + high) / 2.0) < high:
        low, high = (low, middle) if beyond(middle) else (middle, high)
    return low, high
