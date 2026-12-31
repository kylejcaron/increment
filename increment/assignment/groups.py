"""The groups of units that get their own weights, found by splitting on text properties."""

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy import special

from increment.pool import spread_of

LIMIT = 0.01  # the chance of the best split, times the splits tested, must stay under this


@dataclass(eq=False)
class _Node:
    when: dict[str, list[str]]  # the properties of a unit in the group
    rows: np.ndarray  # a mask over every unit
    sides: tuple["_Node", "_Node"] | None = None


class _Tally(NamedTuple):
    """One metric's results by value and arm on a node, with their totals over the values."""

    n: np.ndarray  # units with a value and a metric (the goal, or the bar), by value then arm
    s: np.ndarray  # the sums of the metric, in the same shape; a number's about its mean
    n_all: np.ndarray  # by arm: the totals of n over the values
    s_all: np.ndarray  # by arm: the totals of s over the values
    need: int  # results an arm needs on each side of a split to be tested
    # a number: each value's sums of squares of the metric, about the group's mean
    q: np.ndarray | None = None
    q_all: np.ndarray | None = None  # a number: by arm, the totals of q over the values
    floor: float = 0.0  # a number: the least variance an arm's results may have, per unit


@dataclass(frozen=True, slots=True)
class _Chosen:
    log_chance: float  # the log of the chance: the chance itself underflows to 0 for a large Q
    node: _Node
    name: str
    labels: tuple[str, ...]  # the values of the property, sorted
    codes: np.ndarray  # each unit's place among them; -1 where none
    value: int  # the place of the value on the side that is split off
    present: np.ndarray  # the places present in the group, sorted


def find_groups(
    arm: np.ndarray,
    values: Sequence[np.ndarray],
    rates: Sequence[bool],
    enough: Sequence[int],
    properties: dict[str, np.ndarray],
    leading: Callable[[np.ndarray], int],
) -> list[tuple[dict[str, list[str]], np.ndarray]]:
    """The groups as (when, mask over units), or none when no split is found (§2.5).

    `arm` is each unit's place; `values` each metric's value per unit, NaN where missing, and
    `rates` says which metrics are yes or no; the others are numbers, with `enough` results per
    arm on each side. With two metrics, the second is a bar. `properties` are the text columns
    to split on, by name. `leading` names the arm that leads a side's units, or -1.
    """
    texts = {name: _text(column) for name, column in properties.items()}
    arms = int(arm.max()) + 1 if arm.size else 0
    root = _Node({}, np.ones(arm.shape, dtype=bool))
    while True:
        best, tested = _cheapest(_leaves(root), texts, arm, arms, values, rates, enough)
        if best is None or best.log_chance + math.log(tested) >= math.log(LIMIT):
            break
        _grow(best)
    groups = _settle(root, leading)
    return [] if groups == [root] else [(dict(node.when), node.rows) for node in groups]


def _text(column: np.ndarray) -> tuple[tuple[str, ...], np.ndarray]:
    """A text column's labels, sorted, and each unit's place among them; -1 where it has none."""
    values = [None if v is None or (isinstance(v, float) and np.isnan(v)) else v for v in column]
    labels = tuple(sorted({v for v in values if v is not None}))
    place = {label: k for k, label in enumerate(labels)}
    codes = np.array([-1 if v is None else place[v] for v in values], dtype=np.intp)
    return labels, codes


def _leaves(node: _Node) -> list[_Node]:
    return [node] if node.sides is None else _leaves(node.sides[0]) + _leaves(node.sides[1])


def _cheapest(
    leaves: list[_Node],
    texts: dict[str, tuple[tuple[str, ...], np.ndarray]],
    arm: np.ndarray,
    arms: int,
    values: Sequence[np.ndarray],
    rates: Sequence[bool],
    enough: Sequence[int],
) -> tuple[_Chosen | None, int]:
    """The split with the smallest chance, and how many splits were tested in all."""
    best, tested = None, 0
    log_twice = math.log(2) if len(values) == 2 else 0.0  # with a bar, a split's chance doubles
    for node in leaves:
        rows = np.flatnonzero(node.rows)
        for name, (labels, codes) in texts.items():
            code = codes[rows]
            present = np.unique(code[code >= 0])
            if present.size < 2:
                continue
            tests = [
                tally
                for m, rate in enumerate(rates)
                if (
                    tally := _counts(
                        code, arm[rows], values[m][rows], len(labels), arms, enough[m], rate
                    )
                )
                is not None
            ]
            # with two values, one split: the first value's side against the other
            for value in present[:1] if present.size == 2 else present:
                log_chance = _chance_of(int(value), tests)
                if log_chance is None:
                    continue
                log_chance = min(0.0, log_twice + log_chance)  # a chance is at most 1
                tested += 1
                if best is None or log_chance < best.log_chance:
                    best = _Chosen(log_chance, node, name, labels, codes, int(value), present)
    return best, tested


def rounding_tolerance(n: int, size: float) -> float:
    """How far the mean of n numbers of this size can be off by rounding."""
    return min(n * sys.float_info.epsilon, 1e-6) * size


def _counts(
    code: np.ndarray,
    arm: np.ndarray,
    goal: np.ndarray,
    width: int,
    arms: int,
    need: int,
    rate: bool,  # noqa: FBT001
) -> _Tally | None:
    """Each value's results by arm: the units with a value and a goal, counted and summed.

    A number also gets each value's sums of squares about the group's mean. None when the
    results do not vary on a number, so that it is not tested.
    """
    ok = (code >= 0) & ~np.isnan(goal)
    cell = code[ok] * arms + arm[ok]
    y = goal[ok]
    n = np.bincount(cell, minlength=width * arms).reshape(width, arms)
    if rate:
        s = np.bincount(cell, weights=y, minlength=width * arms).reshape(width, arms)
        return _Tally(n, s, n.sum(axis=0), s.sum(axis=0), need)
    # a spread within rounding of the results' size is no spread
    if y.size == 0 or np.ptp(y) <= rounding_tolerance(y.size, np.abs(y).max()):
        return None
    floor = 1e-12 * y.var()
    # deviations under about 1e-155 square to a floor of 0, deep in the tree: nothing to test
    if floor == 0:
        return None
    z = y - y.mean()
    s = np.bincount(cell, weights=z, minlength=width * arms).reshape(width, arms)
    q = np.bincount(cell, weights=z * z, minlength=width * arms).reshape(width, arms)
    return _Tally(n, s, n.sum(axis=0), s.sum(axis=0), need, q, q.sum(axis=0), floor)


def _chance_of(value: int, tests: list[_Tally]) -> float | None:
    """The smallest log chance over the metrics tested on this split; None when none is tested."""
    found = None
    for tally in tests:
        n_side, s_side = tally.n[value], tally.s[value]
        n_rest, s_rest = tally.n_all - n_side, tally.s_all - s_side
        arms = np.flatnonzero((n_side >= tally.need) & (n_rest >= tally.need))
        if arms.size < 2:
            continue
        q_side = q_rest = None
        if tally.q is not None:
            q_side = tally.q[value][arms]
            q_rest = (tally.q_all - tally.q[value])[arms]
        side, side_var = _side(n_side[arms], s_side[arms], q_side, tally.floor)
        rest, rest_var = _side(n_rest[arms], s_rest[arms], q_rest, tally.floor)
        spread = spread_of(side - rest, side_var + rest_var, 0.05)
        log_chance = _log_chance(spread.q, arms.size - 1)
        if found is None or log_chance < found:
            found = log_chance
    return found


def _side(
    n: np.ndarray, s: np.ndarray, q: np.ndarray | None, floor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Each arm's average on one side of a split, and the variance of that average (§2.5).

    A yes or no metric adds one yes and one no. A number's variance comes from its sums of
    squares about the mean, floored: an arm with no spread on a side is tested at the floor.
    """
    if q is None:
        mean = (s + 1) / (n + 2)
        return mean, mean * (1 - mean) / (n + 2)
    mean = s / n
    variance = np.maximum((q - s * mean) / (n - 1), floor)
    return mean, variance / n


def _log_chance(q: float, df: int) -> float:
    """The log of the chance of Cochran's Q on df degrees of freedom (§2.5).

    The chi-square tail is exact while it is a normal float. Past that it underflows to 0, and
    the log comes from the continued fraction of the upper incomplete gamma, which converges there.
    """
    tail = special.chdtrc(df, q)
    if tail >= sys.float_info.min:
        return math.log(tail)
    a, x = df / 2, q / 2
    return -x + a * math.log(x) - special.gammaln(a) + math.log(_gamma_fraction(a, x))


def _gamma_fraction(a: float, x: float) -> float:
    """Continued fraction of the upper incomplete gamma, by Lentz's method, for x > a + 1."""
    tiny = 1e-300
    b = x + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = d if abs(d) > tiny else tiny
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        d = 1 / d
        step = d * c
        h *= step
        if abs(step - 1) < 1e-15:
            break
    return h


def _grow(split: _Chosen) -> None:
    """Replace the group by its two sides: the value's, and the others the group has."""
    node = split.node
    side = node.rows & (split.codes == split.value)
    rest = node.rows & (split.codes >= 0) & (split.codes != split.value)
    others = [split.labels[int(k)] for k in split.present if k != split.value]
    node.sides = (
        _Node({**node.when, split.name: [split.labels[split.value]]}, side),
        _Node({**node.when, split.name: others}, rest),
    )


def _settle(node: _Node, leading: Callable[[np.ndarray], int]) -> list[_Node]:
    """The groups under a node: a split's two sides join again when one arm leads on both."""
    if node.sides is None:
        return [node]
    left = _settle(node.sides[0], leading)
    right = _settle(node.sides[1], leading)
    if len(left) == len(right) == 1:
        arm_left = leading(np.flatnonzero(left[0].rows))
        if arm_left >= 0 and arm_left == leading(np.flatnonzero(right[0].rows)):  # -1: no leader
            node.sides = None
            return [node]
    return left + right
