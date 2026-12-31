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
    tested: tuple[int, ...] = ()  # the arms tested by the split that made the sides
    sides: tuple["_Node", "_Node"] | None = None


class _Tally(NamedTuple):
    """One metric's results by value and arm on a node, with their totals over the values."""

    n: np.ndarray  # units with a value and a goal, by value then arm
    s: np.ndarray  # the sums of their goal, in the same shape
    n_all: np.ndarray  # by arm: the totals of n over the values
    s_all: np.ndarray  # by arm: the totals of s over the values
    need: int  # results an arm needs on each side of a split to be tested


@dataclass(frozen=True, slots=True)
class _Chosen:
    chance: float
    node: _Node
    name: str
    labels: tuple[str, ...]  # the values of the property, sorted
    codes: np.ndarray  # each unit's place among them; -1 where none
    value: int  # the place of the value on the side that is split off
    present: np.ndarray  # the places present in the group, sorted
    tested: tuple[int, ...]


def find_groups(
    arm: np.ndarray,
    values: Sequence[np.ndarray],
    rates: Sequence[bool],
    enough: Sequence[int],
    properties: dict[str, np.ndarray],
    leading: Callable[[np.ndarray, tuple[int, ...]], int],
) -> list[tuple[dict[str, list[str]], np.ndarray]]:
    """The groups as (when, mask over units), or none when no split is found (§2.5).

    `arm` is each unit's place; `values` each metric's value per unit, NaN where missing, and
    `rates` says which metrics are yes or no, the only ones split on. `properties` are the text
    columns to split on, by name. `leading` names the arm that is best on a set of units.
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
    for node in leaves:
        rows = np.flatnonzero(node.rows)
        for name, (labels, codes) in texts.items():
            code = codes[rows]
            present = np.unique(code[code >= 0])
            if present.size < 2:
                continue
            tests = [
                _counts(code, arm[rows], values[m][rows], len(labels), arms, enough[m])
                for m, rate in enumerate(rates)
                if rate
            ]
            # with two values, one split: the first value's side against the other
            for value in present[:1] if present.size == 2 else present:
                found = _chance_of(int(value), tests)
                if found is None:
                    continue
                tested += 1
                if best is None or found[0] < best.chance:
                    best = _Chosen(
                        found[0], node, name, labels, codes, int(value), present, found[1]
                    )
    return best, tested


def _counts(
    code: np.ndarray,
    arm: np.ndarray,
    goal: np.ndarray,
    width: int,
    arms: int,
    need: int,
) -> _Tally:
    """Each value's results by arm: the units with a value and a goal, counted and summed."""
    ok = (code >= 0) & ~np.isnan(goal)
    cell = code[ok] * arms + arm[ok]
    n = np.bincount(cell, minlength=width * arms).reshape(width, arms)
    s = np.bincount(cell, weights=goal[ok], minlength=width * arms).reshape(width, arms)
    return _Tally(n, s, n.sum(axis=0), s.sum(axis=0), need)


def _chance_of(value: int, tests: list[_Tally]) -> tuple[float, tuple[int, ...]] | None:
    """The smallest chance over the metrics tested on this split, and the arms of that test."""
    found = None
    for tally in tests:
        n_side, s_side = tally.n[value], tally.s[value]
        n_rest, s_rest = tally.n_all - n_side, tally.s_all - s_side
        arms = np.flatnonzero((n_side >= tally.need) & (n_rest >= tally.need))
        if arms.size < 2:
            continue
        chance = _chance(n_side[arms], s_side[arms], n_rest[arms], s_rest[arms])
        if found is None or chance < found[0]:
            found = (chance, tuple(int(k) for k in arms))
    return found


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
    node.tested = split.tested
    node.sides = (
        _Node({**node.when, split.name: [split.labels[split.value]]}, side),
        _Node({**node.when, split.name: others}, rest),
    )


def _settle(node: _Node, leading: Callable[[np.ndarray, tuple[int, ...]], int]) -> list[_Node]:
    """The groups under a node: a split's two sides join again when one arm leads on both."""
    if node.sides is None:
        return [node]
    left = _settle(node.sides[0], leading)
    right = _settle(node.sides[1], leading)
    if len(left) == len(right) == 1:
        arm_left = leading(np.flatnonzero(left[0].rows), node.tested)
        if arm_left == leading(np.flatnonzero(right[0].rows), node.tested):
            node.sides = None
            return [node]
    return left + right
