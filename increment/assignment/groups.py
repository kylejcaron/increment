"""The groups of units that get their own weights, found by splitting on their properties."""

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple, cast

import numpy as np
from scipy import special

from increment.pool import spread_of

LIMIT = 0.01  # the chance of the best split, times the splits tested, must stay under this
MOST_GROUPS = 20  # growing stops at this many groups
FEW_VALUES = 10  # a number with this many values or fewer is cut at each value but the first
When = dict[str, list[str] | dict[str, float]]  # a group's conditions, by property


@dataclass(eq=False)
class _Node:
    when: When  # the conditions a unit of the group meets, by property
    rows: np.ndarray  # a mask over every unit
    sides: tuple["_Node", "_Node"] | None = None


class _Tally(NamedTuple):
    """One metric's results by value or bin and arm on a node, with their totals over them."""

    n: np.ndarray  # units with a value and a metric (the goal, or the bar), by value or bin, arm
    s: np.ndarray  # the sums of the metric, in the same shape; a number's about its mean
    n_all: np.ndarray  # by arm: the totals of n over the values
    s_all: np.ndarray  # by arm: the totals of s over the values
    need: int  # results an arm needs on each side of a split to be tested
    # a number: each value's or bin's sums of squares of the metric, about the group's mean
    q: np.ndarray | None = None
    q_all: np.ndarray | None = None  # a number: by arm, the totals of q over the values
    floor: float = 0.0  # a number: the least variance an arm's results may have, per unit


class _Labels(NamedTuple):
    """A text property: its labels, sorted, and each unit's place among them; -1 where none."""

    labels: tuple[str, ...]
    codes: np.ndarray


class _Cuts(NamedTuple):
    """A number property: its cuts, found over all units with a value, and each unit's bin.

    A unit's bin counts the cuts at or below its value; -1 where it has no value.
    """

    cuts: np.ndarray
    codes: np.ndarray


class _Half(NamedTuple):
    """One side of a split, by arm: units with a value and a metric, and their sums (§2.5)."""

    n: np.ndarray
    s: np.ndarray
    q: np.ndarray | None


@dataclass(frozen=True, slots=True)
class _Chosen:
    log_chance: float  # the log of the chance: the chance itself underflows to 0 for a large Q
    node: _Node
    name: str
    prop: _Labels | _Cuts
    value: int  # the place of the value, or the index of the cut, on the side split off


def find_groups(
    arm: np.ndarray,
    values: Sequence[np.ndarray],
    rates: Sequence[bool],
    enough: Sequence[int],
    properties: dict[str, np.ndarray],
    leading: Callable[[np.ndarray], int],
) -> list[tuple[When, np.ndarray]]:
    """The groups as (when, mask over units), or none when no split is found (§2.5).

    `arm` is each unit's place; `values` each metric's value per unit, NaN where missing, and
    `rates` says which metrics are yes or no; the others are numbers, with `enough` results per
    arm on each side. With two metrics, the second is a bar. `properties` are each property's
    column by name: a float column is a number, any other is text. `leading` names the arm that
    leads a side's units, or -1.
    """
    props = {
        name: _numbers(column) if column.dtype.kind == "f" else _text(column)
        for name, column in properties.items()
    }
    arms = int(arm.max()) + 1 if arm.size else 0
    root = _Node({}, np.ones(arm.shape, dtype=bool))
    while len(_leaves(root)) < MOST_GROUPS:
        best, tested = _cheapest(_leaves(root), props, arm, arms, values, rates, enough)
        if best is None or best.log_chance + math.log(tested) >= math.log(LIMIT):
            break
        _grow(best)
    groups = _settle(root, leading)
    return [] if groups == [root] else [(dict(node.when), node.rows) for node in groups]


def _text(column: np.ndarray) -> _Labels:
    """A text column's labels, sorted, and each unit's place among them; -1 where it has none."""
    values = [None if v is None or (isinstance(v, float) and np.isnan(v)) else v for v in column]
    labels = tuple(sorted({v for v in values if v is not None}))
    place = {label: k for k, label in enumerate(labels)}
    codes = np.array([-1 if v is None else place[v] for v in values], dtype=np.intp)
    return _Labels(labels, codes)


def _numbers(column: np.ndarray) -> _Cuts:
    """A number's cuts (§2.5), over all units with a finite value, and each unit's bin among them.

    Each value but the smallest when there are FEW_VALUES values or fewer, else the nine deciles.
    """
    finite = np.isfinite(column)
    have = column[finite]
    values = np.unique(have)
    if values.size <= FEW_VALUES:
        cuts = values[1:]
    else:
        cuts = np.unique(np.quantile(have, np.arange(1, 10) / 10, method="lower"))
    cuts = cuts + 0.0  # -0.0 + 0.0 is 0.0, so a cut at zero is named as zero
    codes = np.searchsorted(cuts, column, side="right")
    codes[~finite] = -1
    return _Cuts(cuts, codes)


def _leaves(node: _Node) -> list[_Node]:
    return [node] if node.sides is None else _leaves(node.sides[0]) + _leaves(node.sides[1])


def _cheapest(
    leaves: list[_Node],
    props: dict[str, _Labels | _Cuts],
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
        for name, prop in props.items():
            code = prop.codes[rows]
            if isinstance(prop, _Labels):
                present = np.unique(code[code >= 0])
                if present.size < 2:
                    continue
                width = len(prop.labels)
                # with two values, one split: the first value's side against the other
                places = present[:1] if present.size == 2 else present
            else:
                width = prop.cuts.size + 1
                places = range(prop.cuts.size)
            tests = [
                tally
                for m, rate in enumerate(rates)
                if (
                    tally := _counts(code, arm[rows], values[m][rows], width, arms, enough[m], rate)
                )
                is not None
            ]
            if isinstance(prop, _Labels):
                sums = [(t, t.n, t.s, t.q) for t in tests]
            else:  # a cut's sides are running totals of the bins
                sums = [
                    (
                        t,
                        np.cumsum(t.n, axis=0),
                        np.cumsum(t.s, axis=0),
                        None if t.q is None else np.cumsum(t.q, axis=0),
                    )
                    for t in tests
                ]
            for place in places:
                splits = [
                    (t, _Half(n[place], s[place], None if q is None else q[place]))
                    for t, n, s, q in sums
                ]
                log_chance = _chance_of(splits)
                if log_chance is None:
                    continue
                log_chance = min(0.0, log_twice + log_chance)  # a chance is at most 1
                tested += 1
                if best is None or log_chance < best.log_chance:
                    best = _Chosen(log_chance, node, name, prop, int(place))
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


def _chance_of(splits: list[tuple[_Tally, _Half]]) -> float | None:
    """The smallest log chance over the metrics tested on a split; None when none is tested.

    Each metric comes with one side's sums; the other side is the rest of the node.
    """
    found = None
    for tally, part in splits:
        n_rest, s_rest = tally.n_all - part.n, tally.s_all - part.s
        arms = np.flatnonzero((part.n >= tally.need) & (n_rest >= tally.need))
        if arms.size < 2:
            continue
        q_part = q_rest = None
        if part.q is not None and tally.q_all is not None:
            q_part = part.q[arms]
            q_rest = (tally.q_all - part.q)[arms]
        mean, var = _side(part.n[arms], part.s[arms], q_part, tally.floor)
        rest, rest_var = _side(n_rest[arms], s_rest[arms], q_rest, tally.floor)
        spread = spread_of(mean - rest, var + rest_var, 0.05)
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
    """Replace the group by its two sides: a text value's, and the others the group has; or a
    number's below its cut, and from it. A number's sides keep the bounds the group has."""
    node, prop, codes, k = split.node, split.prop, split.prop.codes, split.value
    if isinstance(prop, _Labels):
        side = node.rows & (codes == k)
        rest = node.rows & (codes >= 0) & (codes != k)
        present = np.unique(codes[node.rows & (codes >= 0)])
        others = [prop.labels[int(j)] for j in present if j != k]
        node.sides = (
            _Node({**node.when, split.name: [prop.labels[k]]}, side),
            _Node({**node.when, split.name: others}, rest),
        )
    else:
        cut = float(prop.cuts[k])
        bounds = cast("dict[str, float]", node.when.get(split.name, {}))
        below = node.rows & (codes >= 0) & (codes <= k)
        above = node.rows & (codes > k)
        node.sides = (
            _Node({**node.when, split.name: {**bounds, "below": cut}}, below),
            _Node({**node.when, split.name: {**bounds, "at_least": cut}}, above),
        )


def _settle(node: _Node, leading: Callable[[np.ndarray], int]) -> list[_Node]:
    """The groups under a node: a split's two sides join again when one arm leads on both, and
    that arm leads the node's units too, since pooled results can be led by another arm."""
    if node.sides is None:
        return [node]
    left = _settle(node.sides[0], leading)
    right = _settle(node.sides[1], leading)
    if len(left) == len(right) == 1:
        arm = leading(np.flatnonzero(left[0].rows))
        # -1 is no leader: a side that no arm leads never joins
        if arm >= 0 and arm == leading(np.flatnonzero(right[0].rows)):
            if arm == leading(np.flatnonzero(node.rows)):
                node.sides = None
                return [node]
    return left + right
