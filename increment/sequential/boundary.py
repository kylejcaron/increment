"""The asymptotic test that may be read at every look: means, ratios and conversions, one covariate.

The gap between treatment's value and (1 + lift) times control's is compared with a boundary that a
running mean of independent units crosses, at any number of units, with chance at most the level; so
the lifts whose gap stays inside it are a confidence set at every look. It is an approximation that
improves with units. Section numbers are those of docs/development/methods/sequential.md.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from itertools import product
from typing import NamedTuple

from scipy import special

from increment.cells import Test
from increment.compare import slope, weak
from increment.moments import Moments, covariance, exact_mean, spread
from increment.numerics import Ends, quadratic_set, up

OPEN: tuple[Ends, ...] = ((None, None),)  # every lift
LEAST = 20  # units in each arm before a verdict at 0.05: with fewer, false alarms exceed the level
# The `gap_skewness` below which arms are compared. It is less than SKEWED_GAP because looks at arms
# that are cut to a limit all sit at it: from 0.05 on, one-sided false alarms exceed the level.
ADMITTED = 0.04


def least(level: float) -> int:
    """The units in each arm before a verdict: twice as many for each tenth of the level."""
    tenths = max(math.log10(0.05) - math.log10(level), 0.0)
    return math.ceil(LEAST * 2.0**tenths - 1e-9)


def comparable(skewness: float, small: float) -> float:
    """The most units of a larger arm that, beside `small` units of the other, leave the
    `gap_skewness` of such values below ADMITTED; infinite where any number does.
    """
    share = small * (ADMITTED / skewness) ** 2 if skewness else math.inf
    if share >= 1.0:
        return math.inf
    # Solves (m - small)^2 = share * m * (m + small) for the larger m.
    return small * (2.0 + share + math.sqrt(share * (share + 8.0))) / (2.0 * (1.0 - share))


def lone_skewness(skewness: float, units: int, other: int) -> float:
    """The `gap_skewness` where only the arm with `units` has such values, and the `other` units have
    their spread alone: nothing there cancels it.
    """
    return abs(skewness) / math.sqrt(units) / (1.0 + units / other) ** 1.5


class LiftBounds(NamedTuple):
    """What a test at one level says of the lift."""

    pieces: tuple[Ends, ...] = OPEN  # the lifts not ruled out; None: no end on that side
    rejected: bool | None = None  # None: nothing could be tested
    direction: str | None = None  # "higher" or "lower", of the metric itself; None: not settled
    reason: str | None = None  # why there is no set, a word of REASONS
    difference: Ends = OPEN[0]  # those not ruled out, where the difference is what is tested


class Boundary(NamedTuple):
    """How far an estimate may stray at any number of units (§2.2, §12.2)."""

    information: float  # units times the squared width of the mixture over effects

    @classmethod
    def tuned(cls, level: float, expected: int, units: int) -> "Boundary":
        """The one that is narrowest at `expected` units, read at `units`."""
        # Solves x - ln(1 + x) = -2 ln(level). It moves width and not validity, so a level whose
        # square no float holds takes that of a larger one.
        best = -1.0 - special.lambertw(-(max(level, 1e-150) ** 2) / math.e, -1).real
        return cls(float(best) / expected * units)

    def log_e(self, square: Fraction | float) -> float:
        """The evidence of an estimate this many squared standard errors from the null."""
        shrunk = float(square) * self.information / (1.0 + self.information)
        return (shrunk - math.log1p(self.information)) / 2.0

    def square(self, level: float) -> Fraction:
        """The squared standard errors within which a level rules nothing out, rounded up."""
        found = math.log1p(self.information) - 2.0 * math.log(level)
        return up(Fraction(found) * (1 + 1 / Fraction(self.information)) * (1 + Fraction(1, 2**50)))


@dataclass(frozen=True, slots=True)
class JointArms:
    """Two arms' values with their joint error, before the level of a test is known."""

    control: Fraction
    treatment: Fraction
    boundary: Boundary
    alpha: float  # the plan's level, at which a ratio's denominators must be told from 0
    reason: str | None = None  # why there is no set, a word of REASONS
    # The variance of the gap at a lift x is `gap + 2 cross x + base x^2`; None beside a reason, and
    # when neither arm has a spread.
    variance: tuple[Fraction, Fraction, Fraction] | None = None
    steady: Fraction | None = None  # the least squared mean over variance of a ratio's denominators
    slopes: tuple[Fraction, ...] = ()  # of the metric's own columns, on the covariate
    flat: int | None = None  # the place of an arm whose units are all alike, treatment's being 1

    @property
    def lift(self) -> Fraction | None:
        """The estimate; None where control's value is 0 or below, which no lift can say the way of."""
        return self.treatment / self.control - 1 if self.control > 0 else None

    def _on_difference(self, test: Test) -> bool:
        """Whether the difference is tested: a lift over 0 or below would have the wrong sign."""
        return test.scale == "diff" or self.control <= 0

    def _gap(self, test: Test) -> tuple[Fraction, Fraction]:
        """How far treatment lies from what the null makes of control, and the variance of that."""
        x, (gap, cross, base) = Fraction(test.null), self.variance
        if test.scale == "diff":
            return self.treatment - self.control - x, gap
        return self.treatment - (1 + x) * self.control, gap + 2 * x * cross + x * x * base

    def log_e(self, test: Test) -> float:
        """The evidence against the null, comparable with that of other cells (§2.3)."""
        if self.variance is None or not self._resolved(self.boundary.square(self.alpha)):
            return -math.inf
        if test.null and test.scale == "lift" and self.control <= 0:
            return -math.inf
        gap, variance = self._gap(test)
        wrong_side = gap <= 0 if test.side == "greater" else gap >= 0
        if variance <= 0 or (test.side != "two-sided" and wrong_side):
            return -math.inf
        square = gap * gap / variance
        return self.boundary.log_e(square if self.steady is None else min(square, self.steady))

    def _resolved(self, square: Fraction | float) -> bool:
        return self.steady is None or not weak(1 / self.steady, Fraction(square))

    def spent(self, test: Test) -> float:
        """The level a test's set is cut at: one minus the confidence its row reads.

        A one-sided test spends one tail of a boundary with two; in a family its set must agree
        with the evidence it is selected by, which has both.
        """
        return test.spent() if test.use == "alone" else test.level

    def cut(self, test: Test) -> LiftBounds:
        """The lifts not ruled out at the level of a test, and its verdict (§2.2, §4.1)."""
        if self.reason:
            return LiftBounds(reason=self.reason)
        k = Fraction(self.boundary.square(self.spent(test)))
        if not self._resolved(k):
            return LiftBounds(reason="weak_denominator")
        gap, variance = self._gap(test) if self.variance else (0, 0)
        if variance <= 0:
            return LiftBounds(reason="zero_variance")
        side = test.side if test.opens else "two-sided"  # only a selected row opens an end
        pieces = self._lifts(k, side) if self.control > 0 else OPEN
        difference = self._differences(k, side) if self._on_difference(test) else OPEN[0]
        if test.null and test.scale == "lift" and self.control <= 0:
            return LiftBounds(reason="nonpositive_mean", difference=difference)
        rejected = gap * gap > k * variance
        if test.side != "two-sided":
            rejected = rejected and (gap > 0) == (test.side == "greater")
        if not rejected:
            return LiftBounds(pieces, False, difference=difference)
        # Where control may be negative or positive, only some lifts say which way the metric moved.
        settled = not test.null or test.scale == "diff" or (test.null < 0) == (gap > 0)
        settled = settled or self.control**2 > k * self.variance[2]
        direction = ("higher" if gap > 0 else "lower") if settled else None
        return LiftBounds(pieces, True, direction, difference=difference)

    def _lifts(self, k: Fraction, side: str) -> tuple[Ends, ...]:
        """The lifts whose gap is within the boundary."""
        at_none, cross, base = self.variance
        change, control = self.treatment - self.control, self.control
        try:
            pieces = quadratic_set(
                control * control - k * base,
                -2 * (change * control + k * cross),
                change * change - k * at_none,
            )
        except ArithmeticError:  # an end is past the floats, or two pieces touch
            pieces = OPEN
        return pieces if side == "two-sided" else self._joined(pieces, side)

    def _differences(self, k: Fraction, side: str) -> Ends:
        """The differences whose gap is within the boundary."""
        change = self.treatment - self.control
        square = change * change - k * self.variance[0]
        try:
            ((lower, upper),) = quadratic_set(Fraction(1), -2 * change, square)
        except ArithmeticError:  # an end is past the floats
            return OPEN[0]
        return (lower if side != "less" else None), (upper if side != "greater" else None)

    def _joined(self, pieces: tuple[Ends, ...], side: str) -> tuple[Ends, ...]:
        """The set and every lift on the side that a one-sided test never rules out."""
        lift = self.lift
        at = next(i for i, piece in enumerate(pieces) if _holds(piece, lift))
        if side == "greater":
            return (*pieces[:at], (pieces[at][0], None))
        return ((None, pieces[at][1]), *pieces[at + 1 :])


def _holds(piece: Ends, value: Fraction) -> bool:
    lower, upper = piece
    return (lower is None or lower <= value) and (upper is None or value <= upper)


def contrast(
    kind: str,
    arms: tuple[Moments, Moments],
    covariate: str | None,
    boundary: Boundary,
    alpha: float,
    level: float,
) -> JointArms | str:
    """Control and treatment compared, each with a unit or more, for a test first made at `level`; a
    reason when not even their values can be given (§3).
    """
    own, names, n = 2 if kind == "ratio" else 1, arms[0].names, [arm.n for arm in arms]
    means = [[exact_mean(arm, j) for j in range(own)] for arm in arms]
    slopes, x = [Fraction(0)] * own, None
    if covariate is not None:
        x = names.index(covariate)
        varying = [arm for arm in arms if arm.n > 1]
        found = [slope(varying, x, y) for y in range(own)]
        if found[0] is None:
            return "constant_covariate" if min(n) > 1 else "too_few_units"
        slopes, at = list(map(Fraction, found)), [exact_mean(arm, x) for arm in arms]
        centre = (n[0] * at[0] + n[1] * at[1]) / sum(n)
        for held, moved in zip(means, at, strict=True):
            held[:] = [mean - by * (moved - centre) for mean, by in zip(held, slopes, strict=True)]
    bottoms = [held[1] if own == 2 else Fraction(1) for held in means]
    if not all(bottoms):
        return "zero_denominator"
    values = [held[0] / bottom for held, bottom in zip(means, bottoms, strict=True)]

    def weights(arm: int, lead: Sequence[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
        """What each column's mean, in control and in treatment, weighs in a number of one arm that
        `lead` takes from that arm's own columns; the covariate's common mean moves with both arms.
        """
        found = [Fraction(0)] * len(names), [Fraction(0)] * len(names)
        for j, by in enumerate(lead):
            found[arm][j] += by
        if x is not None:
            pull = sum(by * lead[y] for y, by in enumerate(slopes)) * Fraction(n[1 - arm], sum(n))
            found[arm][x] -= pull
            found[1 - arm][x] += pull
        return found

    if min(n) < least(level):
        return JointArms(*values, boundary, alpha, "too_few_units")
    if min(bottoms) < 0:
        return JointArms(*values, boundary, alpha, "nonpositive_denominator")
    leads = [
        [1 / bottom, -value / bottom][:own] for value, bottom in zip(values, bottoms, strict=True)
    ]
    steady = None
    if own == 2:
        errors = [_joint(arms, one, one, n=n) for one in (weights(arm, [0, 1]) for arm in (0, 1))]
        held = [b * b / error for b, error in zip(bottoms, errors, strict=True) if error]
        steady = min(held, default=None)
    # Before the covariate, too: what that explains varies also where the outcome has one value.
    varying = [
        all(_varies(arm, lead, slopes, column) for column in {x, None})
        for arm, lead in zip(arms, leads, strict=True)
    ]
    if not any(varying):
        return JointArms(*values, boundary, alpha, steady=steady)
    # Units that are all alike do not show how such units differ. If treatment did nothing they
    # differ as the other arm's do, so that arm's spread stands in, over their own number: of its
    # values as they are, a ratio's over its own denominator.
    flat, spreads = None if all(varying) else varying.index(False), arms
    if flat is not None:
        spreads, leads = (arms[1 - flat],) * 2, (leads[1 - flat],) * 2
    control, treatment = (weights(arm, lead) for arm, lead in enumerate(leads))
    gap = tuple(
        [a - b for a, b in zip(*pair, strict=True)] for pair in zip(treatment, control, strict=True)
    )
    joint = partial(_joint, spreads, n=n)
    variance = joint(gap, gap), -joint(gap, control), joint(control, control)
    return JointArms(*values, boundary, alpha, None, variance, steady, tuple(slopes), flat)


def _joint(
    arms: Sequence[Moments], one: Sequence, other: Sequence, *, n: Sequence[int]
) -> Fraction:
    """The covariance of two weighted sums of the means of both arms' columns, over `n` units."""
    parts = zip(arms, one, other, n, strict=True)
    return sum(_spread(arm, left, right) / units for arm, left, right, units in parts)


def _spread(arm: Moments, left: Sequence[Fraction], right: Sequence[Fraction]) -> Fraction:
    """One arm's part, for each of its units: over n where the plain comparison has n - 1. Nothing
    varies with a number that rounding alone moves.
    """
    total = spread(arm, list(enumerate(left)))
    if total and left != right:
        total = Fraction(0)
        if spread(arm, list(enumerate(right))):
            pairs = product(enumerate(left), enumerate(right))
            total = sum(
                a * b * Fraction(covariance(arm, i, j)) for (i, a), (j, b) in pairs if a * b
            )
    return total * (arm.n - 1) / arm.n


def _varies(
    arm: Moments, lead: Sequence[Fraction], slopes: Sequence[Fraction], x: int | None
) -> bool:
    """Whether an arm's units differ in what its value is made of."""
    own = [Fraction(0)] * len(arm.names)
    for y, by in enumerate(lead):
        own[y] += by
        if x is not None:
            own[x] -= by * slopes[y]
    return bool(_spread(arm, own, own))
