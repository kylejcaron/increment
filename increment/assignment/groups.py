"""The groups of units that get their own weights, found by splitting on text properties."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from increment.pool import spread_of

LIMIT = 0.01  # the chance of the best split, times the splits tested, must stay under this


@dataclass(eq=False)
class _Node:
    when: dict[str, list[str]]  # the properties of a unit in the group
    rows: np.ndarray  # a mask over every unit
    sides: tuple["_Node", "_Node"] | None = None


class _Tally(NamedTuple):
    """One metric's results by value and arm on a node, with their totals over the values."""

    n: np.ndarray  # units with a value and a goal, by value then arm
    s: np.ndarray  # the sums of their goal, in the same shape
    n_all: np.ndarray  # by arm: the totals of n over the values
    s_all: np.ndarray  # by arm: the totals of s over the values
    need: int  # results an arm needs on each side of a split to be tested
    q: np.ndarray | None = (
        None  # a number: each value's sums of squares of the goal, about the mean
    )
    q_all: np.ndarray | None = None  # a number: by arm, the totals of q over the values
    floor: float = 0.0  # a number: the least variance an arm's results may have, per unit


@dataclass(frozen=True, slots=True)
class _Chosen:
    chance: float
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
        if best is None or best.chance * tested >= LIMIT:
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
    twice = 2 if len(values) == 2 else 1  # with a bar, the chance of a split is doubled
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
                chance = _chance_of(int(value), tests)
                if chance is None:
                    continue
                chance = min(1.0, twice * chance)
                tested += 1
                if best is None or chance < best.chance:
                    best = _Chosen(chance, node, name, labels, codes, int(value), present)
    return best, tested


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
    if y.size == 0 or np.ptp(y) == 0:
        return None
    z = y - y.mean()
    s = np.bincount(cell, weights=z, minlength=width * arms).reshape(width, arms)
    q = np.bincount(cell, weights=z * z, minlength=width * arms).reshape(width, arms)
    floor = 1e-12 * y.var()
    return _Tally(n, s, n.sum(axis=0), s.sum(axis=0), need, q, q.sum(axis=0), floor)


def _chance_of(value: int, tests: list[_Tally]) -> float | None:
    """The smallest chance over the metrics tested on this split; None when none is tested."""
    found = None
    for tally in tests:
        n_side, s_side = tally.n[value], tally.s[value]
        n_rest, s_rest = tally.n_all - n_side, tally.s_all - s_side
        arms = np.flatnonzero((n_side >= tally.need) & (n_rest >= tally.need))
        if arms.size < 2:
            continue
        if tally.q is None:
            chance = _chance(n_side[arms], s_side[arms], n_rest[arms], s_rest[arms])
        else:
            q_side = tally.q[value]
            q_rest = tally.q_all - q_side
            chance = _number_chance(
                n_side[arms],
                s_side[arms],
                q_side[arms],
                n_rest[arms],
                s_rest[arms],
                q_rest[arms],
                tally.floor,
            )
        if found is None or chance < found:
            found = chance
    return found


def _number_chance(
    n_side: np.ndarray,
    s_side: np.ndarray,
    q_side: np.ndarray,
    n_rest: np.ndarray,
    s_rest: np.ndarray,
    q_rest: np.ndarray,
    floor: float,
) -> float:
    """The chance of Cochran's test over the arms, for a number: each side's own variance (§2.5)."""
    side, side_var = _average(n_side, s_side, q_side, floor)
    rest, rest_var = _average(n_rest, s_rest, q_rest, floor)
    return spread_of(side - rest, side_var + rest_var, 0.05).p_value


def _average(
    n: np.ndarray, s: np.ndarray, q: np.ndarray, floor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Each arm's average on one side, and the variance of that average, from its sums about the mean."""
    mean = s / n
    variance = np.maximum((q - s * mean) / (n - 1), floor)
    return mean, variance / n


def _chance(
    n_side: np.ndarray, s_side: np.ndarray, n_rest: np.ndarray, s_rest: np.ndarray
) -> float:
    """The chance of Cochran's test over the arms, each side's rate with one yes and one no added."""
    side = (s_side + 1) / (n_side + 2)
    rest = (s_rest + 1) / (n_rest + 2)
    variance = side * (1 - side) / (n_side + 2) + rest * (1 - rest) / (n_rest + 2)
    return spread_of(side - rest, variance, 0.05).p_value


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
