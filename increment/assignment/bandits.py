"""Traffic weights from results so far (§2.3, §2.4, §3).

Section numbers are those of docs/development/methods/assignment.md.
"""

import copy
import json
import math
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from numbers import Real
from typing import NamedTuple

import numpy as np
from scipy import special

from increment.assignment import FULL, _is_text
from increment.cells import Note
from increment.errors import refuse

GRID = (np.arange(4000) + 0.5) / 4000  # part of the result: other points move the last digit
OWN = 10  # an arm with this many results is judged on its own; below, it borrows from the rest
EVEN = 0.10  # the share of traffic split evenly, so that no arm is starved
MOST_ARMS = 50  # the time grows with the square of the number
MOST_UNITS = 10**12


@dataclass(frozen=True, slots=True)
class BanditWeights:
    """Traffic weights for the next period, and the chances they come from."""

    revision: str  # a name for these weights: the same weights have the same one
    arms: list[dict[str, object]]  # `key` and `weight_bps`, as an experiment's `arms` takes them
    chance_clears_bar: dict[str, float | None] | None
    # by arm; None without `require`, and for an arm with no results on that metric
    chance_right_pick: dict[str, float]  # by arm; rounded, so they need not add up to 1
    even_bps: int  # the even tenth of the traffic, shared out whatever the chances
    steered: list[dict[str, object]]  # `key` and `weight_bps` from the chances alone (§2.4)
    expected: dict[str, float | None]  # by arm: the centre of the goal; None without results
    notes: tuple[Note, ...]  # cautions about these weights; none yet

    def to_dict(self) -> dict[str, object]:
        """The published record, written out field by field in this order."""
        record = {
            "revision": self.revision,
            "arms": self.arms,
            "chance_clears_bar": self.chance_clears_bar,
            "chance_right_pick": self.chance_right_pick,
            "even_bps": self.even_bps,
            "steered": self.steered,
            "expected": self.expected,
            "notes": [
                {"code": note.code, "message": note.message, "details": dict(note.details)}
                for note in self.notes
            ],
        }
        return copy.deepcopy(record)  # as `asdict` gave: a caller's change reaches no field


class _Rate(NamedTuple):
    n: int
    successes: int


class _Number(NamedTuple):
    n: int
    mean: float
    sd: float


class _Averages(NamedTuple):
    """What is believed of every arm's true average on one metric; the arms are independent."""

    below: Callable[[object], np.ndarray]  # each arm's chance to be below x: a row per arm
    above: Callable[[object], np.ndarray]  # the other tail, never one minus the first
    lowest: Callable[[int, np.ndarray], np.ndarray]  # arm k's values with these chances below
    highest: Callable[[int, np.ndarray], np.ndarray]  # and with these chances above


def bandit_weights(
    arms: Mapping[str, Mapping[str, Mapping[str, object]]],
    *,
    minimize: str | None = None,
    maximize: str | None = None,
    require: Mapping[str, Mapping[str, float]] | None = None,
) -> BanditWeights:
    """The next period's traffic: a tenth split evenly, the rest by each arm's chance to be best.

    `arms` maps each arm to its results by metric: `{"n", "mean", "sd"}` for a number per unit,
    `{"n", "successes"}` for yes or no. The best arm has the lowest or highest average of the
    metric in `minimize` or `maximize`, among the arms that clear the bar in `require`, such as
    `{"clean": {"at_least": 0.9}}`; if none does, it is the one nearest the bar.
    With few or mostly-zero results the chances are too sure.
    """
    lower, goal, bar = _goal(minimize, maximize, require)
    keys, on_goal, on_bar = _results(arms, "minimize" if lower else "maximize", goal, bar)
    side, at = bar[1:] if bar else (None, None)
    if on_bar and isinstance(on_bar[0], _Rate) and not 0 < at < 1:
        route = "a bar above 0 and below 1, the share that says yes"
        refuse("out_of_range", field=f"require.{bar[0]}.{side}", value=at, route=route)
    right, clears = _chances(on_goal, lower, on_bar, side == "at_least", at)
    weights = [
        {"key": key, "weight_bps": weight}
        for key, weight in zip(keys, _basis_points(right), strict=True)
    ]
    steered = [
        {"key": key, "weight_bps": weight}
        for key, weight in zip(keys, _steered(right), strict=True)
    ]
    text = json.dumps(weights, ensure_ascii=False, separators=(",", ":"))
    shown = None
    if on_bar:
        found = zip(keys, on_bar, clears, strict=True)
        shown = {key: round(chance, 4) if results.n else None for key, results, chance in found}
    return BanditWeights(
        revision=f"bandit-{sha256(text.encode()).hexdigest()[:16]}",
        arms=weights,
        chance_clears_bar=shown,
        chance_right_pick={key: round(share, 4) for key, share in zip(keys, right, strict=True)},
        even_bps=round(EVEN * FULL),
        steered=steered,
        expected=dict(zip(keys, _centres(on_goal), strict=True)),
        notes=(),
    )


def _chances(
    goal: list[_Rate | _Number],
    lower: bool,  # noqa: FBT001
    bar: list[_Rate | _Number] | None,
    at_least: bool,  # noqa: FBT001
    at: float | None,
) -> tuple[list[float], list[float] | None]:
    """Each arm's chance to be the right pick, and its chance to clear the bar (§2.3)."""
    averages, goal = _averages(goal, None)
    play, miss = np.ones(len(goal)), np.zeros(len(goal))
    results: list[object] = goal
    if bar is not None:
        on_bar, bar = _averages(bar, at)
        results = list(zip(goal, bar, strict=True))
        play, miss = on_bar.above(at).ravel(), on_bar.below(at).ravel()
        if not at_least:
            play, miss = miss, play

    def beaten(k: int, chances: np.ndarray) -> float:
        """The chance over arm k's grid that every other arm is worse."""
        chances[k] = 1.0
        return float(np.prod(chances, axis=0).mean())

    worse = averages.above if lower else averages.below
    right = np.array(
        [
            play[k] * beaten(k, miss[:, None] + play[:, None] * worse(averages.lowest(k, GRID)))
            for k in range(len(goal))
        ]
    )
    if bar is not None:  # nobody clears: the arm nearest the bar
        value, farther = (
            (on_bar.lowest, on_bar.below) if at_least else (on_bar.highest, on_bar.above)
        )
        nearest = np.array(
            [
                miss[k] * beaten(k, farther(value(k, np.maximum(GRID * miss[k], 1e-300))))
                for k in range(len(goal))
            ]
        )
        if nearest.sum() > 0.0:
            right += math.prod(miss.tolist()) * nearest / nearest.sum()
    first = [results.index(one) for one in results]  # equal results share one value, so they tie
    right = right[first]
    return (right / right.sum()).tolist(), None if bar is None else play.tolist()


def _centres(goal: list[_Rate | _Number]) -> list[float | None]:
    """The centre of each arm's goal as believed; None for an arm with no results."""
    if isinstance(goal[0], _Rate):
        return [None if arm.n == 0 else (0.5 + arm.successes) / (arm.n + 1) for arm in goal]
    start, variance, read = _pooled(goal, None)
    return [None if arm.n == 0 else _student(arm, start, variance)[1] for arm in read]


def _averages(
    arms: list[_Rate | _Number], at: float | None
) -> tuple[_Averages, list[_Rate | _Number]]:
    """The arms' true averages, and the results as read; `at` is the bar on the bar's metric."""
    if isinstance(arms[0], _Rate):  # one imaginary result, worth `start` of a success (§3.1)
        start = 0.5 if at is None else at
        a = np.array([[start + arm.successes] for arm in arms])
        b = np.array([[1.0 - start + arm.n - arm.successes] for arm in arms])
        return _Averages(
            below=lambda x: special.betainc(a, b, x),
            above=lambda x: special.betaincc(a, b, x),
            lowest=lambda k, u: special.betaincinv(a[k], b[k], u),
            highest=lambda k, u: special.betainccinv(a[k], b[k], u),
        ), arms
    start, variance, arms = _pooled(arms, at)
    terms = np.array([_student(arm, start, variance) for arm in arms])
    df, centre, scale = terms[:, :1], terms[:, 1:2], terms[:, 2:]
    return _Averages(
        below=lambda x: special.stdtr(df, (x - centre) / scale),
        above=lambda x: special.stdtr(df, -(x - centre) / scale),
        lowest=lambda k, u: centre[k] + scale[k] * special.stdtrit(df[k], u),
        highest=lambda k, u: centre[k] - scale[k] * special.stdtrit(df[k], u),
    ), arms


def _rounding(n: int, size: float) -> float:
    """How far the mean of n numbers of this size can be off by rounding."""
    return min(n * sys.float_info.epsilon, 1e-6) * size


def _pooled(arms: list[_Number], at: float | None) -> tuple[float, float, list[_Number]]:
    """The average an arm starts from, the variance of all results, and the arms as read (§3.2)."""
    seen = [arm for arm in arms if arm.n]
    total = sum(arm.n for arm in seen)
    if not total:
        return 0.0 if at is None else at, 1.0, arms
    first = seen[0].mean  # centred on it, so that a large common offset costs no digits
    average = first + sum(arm.n * (arm.mean - first) for arm in seen) / total
    start = average if at is None else at
    squares = sum((arm.n - 1) * arm.sd**2 + arm.n * (arm.mean - average) ** 2 for arm in seen)
    rounding = _rounding(total, max(abs(arm.mean) for arm in seen))
    if total >= 2 and squares > (total - 1) * rounding**2:
        return start, squares / (total - 1), arms
    gap = average - start  # no spread beyond rounding: every arm is at one level
    level = start if abs(gap) <= rounding else average
    flat = [_Number(arm.n, level, 0.0) if arm.n else arm for arm in arms]
    return start, gap**2 if level != start else 1.0, flat


def _student(arm: _Number, start: float, variance: float) -> tuple[float, float, float]:
    """Degrees of freedom, centre and scale of an arm's true average, as a Student t (§3.2)."""
    n, mean, sd = arm
    if n >= OWN:
        scale = max(sd, 1e-6 * math.sqrt(variance)) / math.sqrt(n)
        return n - 1, mean, max(scale, _rounding(n, abs(mean)))
    offset = mean - start
    rate = variance + (n - 1) * sd**2 / 2.0 + n * offset**2 / (2.0 * (n + 1))
    centre = start + n * offset / (n + 1)
    return n + 2, centre, math.sqrt(rate / ((1.0 + n / 2.0) * (n + 1)))


def _whole(raw: list[float]) -> list[int]:
    """Whole weights that add up: rounded down, what is left to the largest remainders (§2.4)."""
    weights = [math.floor(value) for value in raw]
    by_remainder = sorted(range(len(raw)), key=lambda k: weights[k] - raw[k])
    for k in by_remainder[: FULL - sum(weights)]:
        weights[k] += 1
    return weights


def _basis_points(shares: list[float]) -> list[int]:
    """The published weights: the even tenth plus the chances, in whole basis points."""
    return _whole([FULL * (EVEN / len(shares) + (1.0 - EVEN) * share) for share in shares])


def _steered(shares: list[float]) -> list[int]:
    """The weights from the chances alone; an arm rounded to 0 is raised to 1 (§2.4)."""
    weights = _whole([FULL * share for share in shares])
    for k, weight in enumerate(weights):
        if weight == 0:
            weights[k] = 1
            weights[max(range(len(weights)), key=weights.__getitem__)] -= 1
    return weights


# Reading the goal and the results. Faults are found in reading order (§7.4).


def _goal(
    minimize: object, maximize: object, require: object
) -> tuple[bool, str, tuple[str, str, float] | None]:
    """Whether lower is better, the metric, and the bar as metric, side and value."""
    if (minimize is None) == (maximize is None):
        code = "missing_option" if minimize is None else "conflicting_option"
        route = "exactly one of minimize='<metric>' and maximize='<metric>'"
        refuse(code, field="minimize", value=minimize, route=route)
    lower = maximize is None
    word, metric = ("minimize", minimize) if lower else ("maximize", maximize)
    if not isinstance(metric, str) or not metric:
        refuse("invalid_option", field=word, value=metric, route=f"{word}='<metric>'")
    if require is None:
        return lower, metric, None
    route = "require={'<another metric>': {'at_least': <bar>}} or {'at_most': <bar>}"
    one = isinstance(require, Mapping) and len(require) == 1
    named, bar = next(iter(require.items())) if one else (None, None)
    if not isinstance(named, str) or not named or named == metric:
        refuse("invalid_option", field="require", value=named or require, route=route)
    where = f"require.{named}"
    side = next(iter(bar)) if isinstance(bar, Mapping) and len(bar) == 1 else None
    if side not in ("at_least", "at_most"):
        refuse("invalid_option", field=where, value=bar, route=route)
    return lower, metric, (named, side, _number(bar[side], f"{where}.{side}"))


def _results(
    arms: object, word: str, goal: str, bar: tuple[str, str, float] | None
) -> tuple[list[str], list[_Rate | _Number], list[_Rate | _Number] | None]:
    """The arms by key, and their results on the goal's metric and on the bar's."""
    if not isinstance(arms, Mapping) or not 2 <= len(arms) <= MOST_ARMS:
        found = len(arms) if isinstance(arms, Mapping) else arms
        code = "out_of_range" if isinstance(arms, Mapping) else "invalid_option"
        route = f"arms: a mapping of 2 to {MOST_ARMS} arms to their results"
        refuse(code, field="arms", value=found, route=route)
    for key in arms:
        if not _is_text(key):
            route = "arms: every key as text that is not empty"
            refuse("invalid_option", field="arms", value=key, route=route)
    keys = sorted(arms)
    for key in keys:
        if not isinstance(arms[key], Mapping):
            route = "a mapping of metrics to the arm's results"
            refuse("invalid_option", field=f"arms.{key}", value=arms[key], route=route)
    named = [(word, goal)] + ([("require", bar[0])] if bar else [])
    for said, metric in named:
        if not any(metric in arms[key] for key in keys):
            route = f"{said}: a metric every arm reports"
            refuse("unknown_metric", field=said, value=metric, route=route)
    for _, metric in named:
        for key in keys:
            if metric not in arms[key]:
                route = f"arms.{key}.{metric}: the arm's results, or {{'n': 0, ...}} if it has none"
                refuse("missing_values", field=f"arms.{key}", value=metric, route=route)
    kinds = [[_is_rate(arms[key][metric], key, metric) for key in keys] for _, metric in named]
    for (_, metric), kind in zip(named, kinds, strict=True):
        if len(set(kind)) > 1:
            key = keys[kind.index(not kind[0])]
            route = f"{metric}: the same fields in every arm, as in {keys[0]}"
            value = list(arms[key][metric])
            refuse("invalid_option", field=f"arms.{key}.{metric}", value=value, route=route)
    read = [
        [_summary(arms[key][metric], f"arms.{key}.{metric}", rate=kind[0]) for key in keys]
        for (_, metric), kind in zip(named, kinds, strict=True)
    ]
    return keys, read[0], read[1] if bar else None


def _is_rate(given: object, key: str, metric: str) -> bool:
    fields = set(given) if isinstance(given, Mapping) else set()
    if fields != {"n", "successes"} and fields | {"sd"} != {"n", "mean", "sd"}:
        route = "{'n', 'mean', 'sd'} for a number per unit, {'n', 'successes'} for yes or no"
        refuse("invalid_option", field=f"arms.{key}.{metric}", value=given, route=route)
    return "successes" in fields


def _summary(given: Mapping[str, object], where: str, *, rate: bool) -> _Rate | _Number:
    """One arm's results on one metric; what its `n` makes meaningless is not looked at (§1.4)."""
    n = _count(given["n"], f"{where}.n", MOST_UNITS)
    if rate:
        return _Rate(n, _count(given["successes"], f"{where}.successes", n))
    mean = _number(given["mean"], f"{where}.mean") if n else 0.0
    if n < 2:
        return _Number(n, mean, 0.0)
    if given.get("sd") is None:
        route = f"{where}.sd: the standard deviation of the {n} results"
        refuse("missing_values", field=f"{where}.sd", value=None, route=route)
    sd = _number(given["sd"], f"{where}.sd")
    if sd < 0:
        refuse("out_of_range", field=f"{where}.sd", value=sd, route=f"{where}.sd: 0 or more")
    return _Number(n, mean, sd)


def _number(value: object, where: str) -> float:
    route = f"{where}: 0, or a number of size 1e-100 to 1e100"
    if isinstance(value, bool) or not isinstance(value, Real | Decimal):
        refuse("invalid_option", field=where, value=value, route=route)
    try:
        number = float(value)
    except (OverflowError, ValueError):  # a huge integer; a signalling NaN
        number = math.nan
    if number and not 1e-100 <= abs(number) <= 1e100:
        refuse("out_of_range", field=where, value=value, route=route)
    return number


def _count(value: object, where: str, most: int) -> int:
    number = _number(value, where)
    if not number.is_integer() or not 0 <= number <= most:
        route = f"{where}: a whole number from 0 through {most}"
        refuse("out_of_range", field=where, value=value, route=route)
    return int(number)
