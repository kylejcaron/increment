"""The groups of units that get their own weights, found by splitting on their properties."""

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple, cast

import numpy as np
from scipy import special

from increment.assignment.spread import (
    Weighed,
    cells_of,
    handed_out_by,
    kept_cells,
    weigh,
)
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
    tried: tuple["_Chosen | None", int] | None = None  # its best split and how many were tested


class _Tally(NamedTuple):
    """One metric's results on one side of each split of a node, by split and arm, and in all."""

    n: np.ndarray  # units with a value and a metric (the goal, or the bar)
    s: np.ndarray  # the sums of the metric; a number's about its mean
    q: np.ndarray  # the sums of squares of the same
    n_all: np.ndarray  # by arm: the same three over the node
    s_all: np.ndarray
    q_all: np.ndarray
    need: int  # results an arm needs on each side of a split to be tested
    floor: float | None  # the least variance of an arm's results, per unit; None for a yes or no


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


class Within(NamedTuple):
    """The properties a table shows arms were handed out by, and the cells they cross into."""

    names: tuple[str, ...]  # in the order of vary_by
    of: np.ndarray  # each unit's cell
    bins: list[np.ndarray]  # each property's bin in each cell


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
    props: dict[str, _Labels | _Cuts],
    leading: Callable[[np.ndarray], int],
    within: Within | None,
) -> list[tuple[When, np.ndarray]]:
    """The groups as (when, mask over units), or none when no split is found (§2.5).

    `arm` is each unit's place; `values` each metric's value per unit, NaN where missing, and
    `rates` says which metrics are yes or no; the others are numbers, with `enough` results per
    arm on each side. With two metrics, the second is a bar. `props` are the properties' bins, from
    `properties_of`. `within` is the flagged properties from `within_of`, or None. `leading` names
    the arm that leads a side's units, or -1.
    """
    arms = int(arm.max()) + 1 if arm.size else 0
    root = _Node({}, np.ones(arm.shape, dtype=bool))
    while len(leaves := _leaves(root)) < MOST_GROUPS:
        for leaf in leaves:
            if leaf.tried is None:
                leaf.tried = _cheapest(leaf, props, arm, arms, values, rates, enough, within)
        tried = [leaf.tried for leaf in leaves if leaf.tried is not None]
        tested = sum(count for _, count in tried)
        found = [best for best, _ in tried if best is not None]
        best = min(found, key=lambda split: split.log_chance, default=None)
        if best is None or best.log_chance + math.log(tested) >= math.log(LIMIT):
            break
        _grow(best)
    groups = _settle(root, leading)
    return [] if groups == [root] else [(dict(node.when), node.rows) for node in groups]


def properties_of(properties: dict[str, np.ndarray]) -> dict[str, _Labels | _Cuts]:
    """Each property's bins: a float column is a number, any other is text (§2.5)."""
    return {
        name: _numbers(column) if column.dtype.kind == "f" else _text(column)
        for name, column in properties.items()
    }


def within_of(arm: np.ndarray, props: dict[str, _Labels | _Cuts]) -> Within | None:
    """The properties that the table shows arms were handed out by, and the cells they cross into;
    None when none is shown (§2.5). A unit with no value of a property is in bin 0 of it.
    """
    if not arm.size:
        return None
    arms = int(arm.max()) + 1
    bins = {name: prop.codes + 1 for name, prop in props.items()}
    names = tuple(name for name, code in bins.items() if handed_out_by(code, arm, arms))
    if not names:
        return None
    return Within(names, *cells_of([bins[name] for name in names]))


def _text(column: np.ndarray) -> _Labels:
    """A text column's labels, sorted, and each unit's place among them; -1 where it has none."""
    labels = tuple(sorted(set(column) - {None}))
    place = {None: -1} | {label: k for k, label in enumerate(labels)}
    codes = np.array([place[v] for v in column], dtype=np.intp)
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
    node: _Node,
    props: dict[str, _Labels | _Cuts],
    arm: np.ndarray,
    arms: int,
    values: Sequence[np.ndarray],
    rates: Sequence[bool],
    enough: Sequence[int],
    within: Within | None,
) -> tuple[_Chosen | None, int]:
    """The split of one leaf with the smallest chance, and how many splits were tested in that
    leaf. With `within`, a split's sides are weighed over the cells of the flagged properties
    (§2.5)."""
    best, tested = None, 0
    log_twice = math.log(2) if len(values) == 2 else 0.0  # with a bar, a split's chance doubles
    cells = 1 if within is None else within.bins[0].size
    cell_arm = arm if within is None else within.of * arms + arm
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
            for goal, need, rate in zip(values, enough, rates, strict=True)
            if (
                tally := _counts(
                    code,
                    cell_arm[rows],
                    goal[rows],
                    (width, cells * arms),
                    need,
                    rate=rate,
                    running=isinstance(prop, _Cuts),  # a cut's sides are totals of the bins
                )
            )
            is not None
        ]
        for place in places:
            log_chance = _chance_of(tests, place, within, arms)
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
    shape: tuple[int, int],
    need: int,
    *,
    rate: bool,
    running: bool,
) -> _Tally | None:
    """Each value's results by arm: the units with a value and a goal, counted and summed; with
    `running`, those of each value and the values before it.

    None when the results do not vary on a number, so that it is not tested.
    """
    ok = (code >= 0) & ~np.isnan(goal)
    cell = code[ok] * shape[1] + arm[ok]
    y, floor = goal[ok], None
    if not rate:
        # a spread within rounding of the results' size is no spread
        if y.size == 0 or np.ptp(y) <= rounding_tolerance(y.size, np.abs(y).max()):
            return None
        floor = 1e-12 * y.var()
        # deviations under about 1e-155 square to a floor of 0, deep in the tree: nothing to test
        if floor == 0:
            return None
        y = y - y.mean()

    def added(weights: np.ndarray | None) -> np.ndarray:
        return np.bincount(cell, weights, shape[0] * shape[1]).reshape(shape)

    n, s = added(None), added(y)
    q = s if rate else added(y * y)  # a yes or no is its own square
    totals = [part.sum(axis=0) for part in (n, s, q)]
    if running:
        n, s, q = (np.cumsum(part, axis=0) for part in (n, s, q))
    return _Tally(n, s, q, *totals, need, floor)


def _chance_of(tests: list[_Tally], place: int, within: Within | None, arms: int) -> float | None:
    """The smallest log chance over the metrics tested on a split; None when none is tested. With
    `within`, each side is weighed over the cells of the flagged properties (§2.5)."""
    found = []
    for one in tests:
        side = one.n[place], one.s[place], one.q[place]
        rest = one.n_all - side[0], one.s_all - side[1], one.q_all - side[2]
        if within is not None:
            sides = _weighed_sides(side, rest, one, within, arms)
        else:
            held = np.flatnonzero((side[0] >= one.need) & (rest[0] >= one.need))
            sides = [_side(*(part[held] for part in parts), one.floor) for parts in (side, rest)]
        if sides is None or sides[0][0].size < 2:
            continue
        (mean, var), (other, other_var) = sides
        spread = spread_of(mean - other, var + other_var, 0.05)
        found.append(_log_chance(spread.q, mean.size - 1))
    return min(found, default=None)


def weighed_over(
    units: np.ndarray,
    arm: np.ndarray,
    outcomes: Sequence[np.ndarray],
    rates: Sequence[bool],
    compared: np.ndarray,
    within: Within,
    arms: int,
) -> tuple[np.ndarray, list[Weighed]]:
    """Each metric's compared arms' results over these units, each weighed over the cells
    (`weigh`). While more than two arms are compared and the cells left hold under half of the
    units, the arm that keeps the fewest units alone leaves (`_leaving`); when no cell is
    left, the compared arm with the fewest results leaves, in all metrics at once. Returns the arms
    kept and each metric's weighed results for them, or no results when none is kept.
    """
    cells = within.bins[0].size
    tallies = []
    for y, rate in zip(outcomes, rates, strict=True):
        seen = units[~np.isnan(y[units])]
        # a number's sums are made from its deviations from the set's mean: a large level would
        # otherwise cancel the squares' spread, and the mean is added back to the weighed results
        centre = y[seen].mean() if not rate and seen.size else 0.0
        dev = y[seen] - centre
        idx = within.of[seen] * arms + arm[seen]
        n, s, q = (
            np.bincount(idx, weights, cells * arms).reshape(cells, arms).astype(float)
            for weights in (None, dev, dev * dev)  # a yes or no is its own square
        )
        tallies.append((n, s, q, centre))
    while compared.size:
        raw = np.min([n[:, compared].sum(axis=0) for n, *_ in tallies], axis=0)
        kept = [kept_cells(n, within.bins, compared) for n, *_ in tallies]
        holding = [_holds(n, keep) for (n, *_), keep in zip(tallies, kept, strict=True)]
        if compared.size > 2 and not all(holding):
            leaving = _leaving([n for n, *_ in tallies], within.bins, compared, raw)
        else:
            got = [
                weigh(n, s, q, within.bins, compared, keep)
                for (n, s, q, _), keep in zip(tallies, kept, strict=True)
            ]
            if all(one is not None for one in got):
                return compared, [
                    one._replace(mean=one.mean + centre)
                    for one, (*_, centre) in zip(got, tallies, strict=True)
                ]
            leaving = int(np.argmin(raw))  # two arms share no cell
        compared = np.delete(compared, leaving)
    return compared, []


def _holds(n: np.ndarray, keep: np.ndarray) -> bool:
    """Whether the cells `keep` hold at least half of a set's units (§2.5)."""
    return n[keep].sum() >= 0.5 * n.sum()


def _leaving(
    tables: Sequence[np.ndarray], bins: Sequence[np.ndarray], compared: np.ndarray, raw: np.ndarray
) -> int:
    """The index in `compared` of the arm that keeps the fewest units were it the only arm compared:
    the arm whose own cells hold the least of the set's units, summed over `tables` (one per metric,
    or a side); among equals, the fewest raw results.
    """
    own = [
        sum(float(t[kept_cells(t, bins, compared[i : i + 1])].sum()) for t in tables)
        for i in range(compared.size)
    ]
    return int(np.lexsort((raw, np.asarray(own)))[0])


def _weighed_sides(
    side: Sequence[np.ndarray], rest: Sequence[np.ndarray], one: _Tally, within: Within, arms: int
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """`_side` for the two sides of a split, each weighed over the cells of the flagged properties,
    its effective count standing for its units (§2.5). While more than two arms are compared and a
    side is under half, the arm that keeps the fewest units alone on the thinner such side leaves
    (`_leaving`). None when no two arms can be weighed on both sides.
    """
    near, far = ([part.reshape(-1, arms) for part in parts] for parts in (side, rest))
    fewest = np.minimum(near[0].sum(axis=0), far[0].sum(axis=0))
    compared = np.flatnonzero(fewest >= one.need)
    while True:
        kept = [kept_cells(n, within.bins, compared) for n in (near[0], far[0])]
        pairs = zip((near[0], far[0]), kept, strict=True)
        under = [n for n, keep in pairs if not _holds(n, keep)]
        if compared.size <= 2 or not under:
            break
        thinner = min(under, key=np.sum)
        compared = np.delete(compared, _leaving([thinner], within.bins, compared, fewest[compared]))
    if compared.size < 2 or not all(keep.any() for keep in kept):
        return None
    sides = []
    for parts, keep in zip((near, far), kept, strict=True):
        w = weigh(*parts, within.bins, compared, keep)
        if one.floor is None:
            sides.append(_side(w.count, w.mean * w.count, w.count, None))
        else:
            sides.append((w.mean, np.maximum(w.variance, one.floor / w.count)))
    return sides


def _side(
    n: np.ndarray, s: np.ndarray, q: np.ndarray, floor: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Each arm's average on one side of a split, and the variance of that average (§2.5).

    A yes or no metric adds one yes and one no. A number's variance comes from its sums of
    squares about the mean, floored: an arm with no spread on a side is tested at the floor.
    """
    if floor is None:
        mean = (s + 1) / (n + 2)
        return mean, mean * (1 - mean) / (n + 2)
    mean = s / n
    variance = np.maximum((q - s * mean) / (n - 1), floor)
    return mean, variance / n


def _log_chance(q: float, df: int) -> float:
    """The log of the chance of Cochran's Q on df degrees of freedom (§2.5).

    The chi-square tail is exact while it is a normal float. Past that it underflows to 0, and
    the log comes from Tricomi's U, which the upper incomplete gamma is a multiple of.
    """
    tail = special.chdtrc(df, q)
    if tail >= sys.float_info.min:
        return math.log(tail)
    a, x = df / 2, q / 2
    return -x + a * math.log(x) - special.gammaln(a) + math.log(special.hyperu(1, a + 1, x))


def _grow(split: _Chosen) -> None:
    """Replace the group by its two sides: a text value's, and the others the group has; or a
    number's below its cut, and from it. A number's sides keep the bounds the group has."""
    node, prop, codes, k = split.node, split.prop, split.prop.codes, split.value
    if isinstance(prop, _Labels):
        rest = node.rows & (codes >= 0) & (codes != k)
        others = [prop.labels[int(j)] for j in np.unique(codes[rest])]
        node.sides = (
            _Node({**node.when, split.name: [prop.labels[k]]}, node.rows & (codes == k)),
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
        others = (right[0].rows, node.rows)
        if arm >= 0 and all(arm == leading(np.flatnonzero(rows)) for rows in others):
            return [node]
    return left + right
