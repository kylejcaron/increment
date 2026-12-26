"""Which arm a unit gets, from its id and a configuration; and traffic weights from results so far.

The configuration and the records are the published format the JavaScript SDK reads: shares are
whole basis points, 10,000 to the whole. Section numbers are those of
pilot/features/assignment/method.md.
"""

import json
import math
import re
import sys
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from hashlib import sha256
from itertools import count
from numbers import Real
from typing import NamedTuple, NoReturn

import numpy as np
from scipy import special

from incr.errors import hidden, refuse

FULL = 10_000
CUTOFF = 429_496 * FULL  # words from here on would favour the low buckets: drawn again (§12.1)
SURROGATE = re.compile("[\ud800-\udfff]")  # not text that UTF-8 can hold


@dataclass(frozen=True, slots=True)
class Membership:
    """Whether a unit is held out."""

    protocol: int
    revision: str  # the configuration's
    holdout: str
    group: str  # "held_out" or "eligible"
    group_bps: int  # the chance of that group

    def to_dict(self) -> dict[str, object]:
        """The published record."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Assignment:
    """What a unit gets on one target. Each rate is the chance of passing once it got that far."""

    protocol: int
    revision: str  # the configuration's
    target: str  # as asked: a layer, or an experiment in none
    membership: Membership | None  # None: no holdout covers the target
    experiment: str | None
    arm: str | None  # None unless `status` is "assigned"
    status: str  # "held_out", "unallocated" (no experiment there), "not_enrolled" or "assigned"
    layer_bps: int | None  # the experiment's share of its layer; all of it for one in none
    enrollment_bps: int | None
    arm_bps: int | None

    def to_dict(self) -> dict[str, object]:
        """The published record."""
        return asdict(self)


class Step(NamedTuple):
    """One draw: the last of `starts` that is not above the bucket says what comes next."""

    prefix: bytes  # what is hashed before the unit
    starts: tuple[int, ...]
    nexts: tuple["Step | Assignment | Membership", ...]


@dataclass(frozen=True, slots=True)
class Compiled:
    """A checked configuration that answers for any unit; later edits to it change nothing."""

    revision: str
    targets: Mapping[str, Step] = field(repr=False)
    holdouts: Mapping[str, Step] = field(repr=False)
    placed: Mapping[str, str] = field(repr=False)  # experiment -> the target that draws it

    def assign(self, target: str, unit: str) -> Assignment:
        """What the unit gets on a layer, or on an experiment that is in none."""
        return _walk(_named("target", self.targets, target), _framed_unit(unit))

    def assign_all(self, target: str, units: Iterable[str]) -> list[Assignment]:
        """`assign` for many units, in their order."""
        step = _named("target", self.targets, target)
        return [_walk(step, _framed_unit(unit)) for unit in units]

    def arms(self, experiment: str, units: Iterable[str]) -> list[str | None]:
        """Each unit's arm of an experiment, in a layer or in none; None when it is not in it."""
        found = self.assign_all(_named("experiment", self.placed, experiment), units)
        return [one.arm if one.experiment == experiment else None for one in found]

    def holdout(self, holdout: str, unit: str) -> Membership:
        """Whether a holdout keeps the unit out, whatever the target."""
        return _walk(_named("holdout", self.holdouts, holdout), _framed_unit(unit))


def _named(name: str, steps: Mapping[str, Step | str], asked: object) -> Step | str:
    if type(asked) is not str or asked not in steps:
        reason = "an experiment inside a layer is reached through its layer"
        refuse(
            "invalid_option",
            field=name,
            value=hidden(asked),  # it may be a unit's id, given in the wrong place
            allowed=list(steps),
            route=f"a configured {name}",
            reason=reason if name == "target" else None,
        )
    return steps[asked]


def _is_text(value: object) -> bool:
    return type(value) is str and value != "" and SURROGATE.search(value) is None


def _framed_unit(unit: object) -> bytes:
    if not _is_text(unit):
        route = "the unit's id as text that is not empty, such as str(id)"
        refuse("invalid_option", field="unit", value=hidden(unit), route=route)
    return _framed(unit.encode())


def _framed(text: bytes) -> bytes:
    """The text after its length, so that ("ab", "c") and ("a", "bc") hash apart."""
    return len(text).to_bytes(4, "big") + text


def _prefix(stage: str, key: str) -> bytes:
    return b"increment.alloc.v1\x00" + _framed(stage.encode()) + _framed(key.encode())


def _bucket(prefix: bytes, unit: bytes) -> int:
    """The draw, 0 to 9,999: SHA-256 of the framed parts and an attempt number (§9)."""
    for attempt in count():
        digest = sha256(prefix + unit + attempt.to_bytes(4, "big")).digest()
        word = int.from_bytes(digest[:4], "big")
        if word < CUTOFF:
            return word % FULL


def _walk(step: Step | Assignment | Membership, unit: bytes) -> Assignment | Membership:
    while type(step) is Step:
        step = step.nexts[bisect_right(step.starts, _bucket(step.prefix, unit)) - 1]
    return step


# From a configuration to steps. Faults are found in reading order (§7.4).


class _Experiment(NamedTuple):
    key: str
    enrollment_bps: int
    arms: tuple[tuple[str, int], ...]  # arm and weight, in the order of their keys' bytes


class _Range(NamedTuple):
    start: int
    end: int
    experiment: _Experiment


def compile(config: Mapping[str, object]) -> Compiled:
    """Check a decoded configuration, protocol 1, and return what answers `assign` and `holdout`.

    It names a `revision`, `experiments` (`key`, `enrollment_bps`, `arms` of `key` and
    `weight_bps`), `layers` (`key`, `ranges` of `experiment`, `start_bps`, `end_bps`) and, if any,
    `holdouts` (`key`, `held_out_bps`, `targets`).
    """
    root = _record(
        config, "config", "protocol", "revision", "experiments", "layers", or_none="holdouts"
    )
    _whole(root["protocol"], "protocol", 1, 1)
    revision = _key(root["revision"], "revision")
    experiments = _experiments(root["experiments"])
    layers = _layers(root["layers"], experiments)
    inside = {part.experiment.key for ranges in layers.values() for part in ranges}
    targets = layers | {
        key: (_Range(0, FULL, one),) for key, one in experiments.items() if key not in inside
    }
    holdouts, covers = _holdouts(root.get("holdouts", []), targets, revision)
    steps = {
        key: _target(key, ranges, revision, covers.get(key), layered=key in layers)
        for key, ranges in targets.items()
    }
    placed = {part.experiment.key: key for key, ranges in targets.items() for part in ranges}
    return Compiled(revision, steps, holdouts, placed)


def _target(
    key: str, ranges: Sequence[_Range], revision: str, holdout: Step | None, *, layered: bool
) -> Step:
    """Holdout, layer, enrollment, arm: each a draw of its own (§2.1)."""
    held, eligible = holdout.nexts if holdout else (None, None)

    def out(status: str, *rest: object, membership: Membership | None = eligible) -> Assignment:
        experiment, arm, *rates = rest or (None,) * 5
        return Assignment(1, revision, key, membership, experiment, arm, status, *rates)

    def enter(start: int, end: int, one: _Experiment) -> Step:
        at, rates = 0, (end - start, one.enrollment_bps)
        starts, arms = [], []
        for arm, weight in one.arms:
            starts.append(at)
            arms.append(out("assigned", one.key, arm, *rates, weight))
            at += weight
        chosen = Step(_prefix("arm", one.key), tuple(starts), tuple(arms))
        closed = out("not_enrolled", one.key, None, *rates, None)
        return Step(_prefix("enroll", one.key), (0, one.enrollment_bps), (chosen, closed))

    if layered:
        parts, at = [], 0
        for part in ranges:
            parts += [(at, out("unallocated")), (part.start, enter(*part))]
            at = part.end
        starts, nexts = zip(*parts, (at, out("unallocated")), strict=True)
        step = Step(_prefix("layer", key), starts, nexts)
    else:
        step = enter(*ranges[0])
    if holdout is None:
        return step
    return Step(holdout.prefix, holdout.starts, (out("held_out", membership=held), step))


def _experiments(given: object) -> dict[str, _Experiment]:
    found: dict[str, _Experiment] = {}
    for where, record in _records(given, "experiments", "key", "enrollment_bps", "arms"):
        key = _key(record["key"], f"{where}.key", found)
        enrollment = _whole(record["enrollment_bps"], f"{where}.enrollment_bps", 0, FULL)
        arms: dict[str, int] = {}
        spot = f"{where}.arms"
        if len(_listed(record["arms"], spot)) < 2:
            _bad(spot, record["arms"], "at least two arms")
        for place, arm in _records(record["arms"], spot, "key", "weight_bps"):
            name = _key(arm["key"], f"{place}.key", arms)
            arms[name] = _whole(arm["weight_bps"], f"{place}.weight_bps", 1, FULL)
        if sum(arms.values()) != FULL:
            _bad(spot, sum(arms.values()), "weights that add up to 10000")
        # Code points sort as their UTF-8 bytes do.
        found[key] = _Experiment(key, enrollment, tuple(sorted(arms.items())))
    return found


def _layers(given: object, experiments: Mapping[str, _Experiment]) -> dict[str, tuple[_Range, ...]]:
    found: dict[str, tuple[_Range, ...]] = {}
    placed: set[str] = set()
    for where, record in _records(given, "layers", "key", "ranges"):
        key = _key(record["key"], f"{where}.key", found.keys() | experiments.keys())
        ranges, spot = [], f"{where}.ranges"
        for place, part in _records(record["ranges"], spot, "experiment", "start_bps", "end_bps"):
            name = _key(part["experiment"], f"{place}.experiment")
            if name not in experiments:
                _bad(f"{place}.experiment", name, "a configured experiment")
            if name in placed:
                _bad(f"{place}.experiment", name, "an experiment in no other range")
            placed.add(name)
            start = _whole(part["start_bps"], f"{place}.start_bps", 0, FULL)
            end = _whole(part["end_bps"], f"{place}.end_bps", 0, FULL)
            if start >= end:
                _bad(place, start, "a start_bps below end_bps")
            ranges.append(_Range(start, end, experiments[name]))
        ranges.sort(key=lambda part: part.start)
        for before, after in zip(ranges, ranges[1:], strict=False):
            if after.start < before.end:
                _bad(spot, after.start, "ranges that do not overlap")
        found[key] = tuple(ranges)
    return found


def _holdouts(
    given: object, targets: Mapping[str, object], revision: str
) -> tuple[dict[str, Step], dict[str, Step]]:
    """The holdouts by key, and by the target each covers."""
    found: dict[str, Step] = {}
    covers: dict[str, Step] = {}
    for where, record in _records(given, "holdouts", "key", "held_out_bps", "targets"):
        key = _key(record["key"], f"{where}.key", found.keys() | targets.keys())
        spot = f"{where}.targets"
        if not _listed(record["targets"], spot):
            _bad(spot, record["targets"], "at least one target")
        rate = _whole(record["held_out_bps"], f"{where}.held_out_bps", 0, FULL)
        groups = (("held_out", rate), ("eligible", FULL - rate))
        members = tuple(Membership(1, revision, key, *group) for group in groups)
        found[key] = Step(_prefix("holdout", key), (0, rate), members)
        for index, given_target in enumerate(record["targets"]):
            target = _key(given_target, f"{spot}[{index}]")
            if target not in targets:
                _bad(f"{spot}[{index}]", target, "a layer, or an experiment in none")
            if target in covers:
                _bad(f"{spot}[{index}]", target, "a target no holdout covers yet")
            covers[target] = found[key]
    return found, covers


def _bad(where: str, value: object, needs: str) -> NoReturn:
    refuse("invalid_definition", field=where, value=value, route=f"{where}: {needs}")


def _record(
    value: object, where: str, *fields: str, or_none: str | None = None
) -> dict[str, object]:
    if type(value) is not dict:
        _bad(where, value, f"an object with {', '.join(fields)}")
    for name in fields:
        if name not in value:
            _bad(where, f"no {name}", f"an object with {', '.join(fields)}")
    unknown = [name for name in value if name not in fields and name != or_none]
    if unknown:
        _bad(where, unknown[0], f"no fields but {', '.join(filter(None, [*fields, or_none]))}")
    return value


def _listed(value: object, where: str) -> list:
    if type(value) is not list:
        _bad(where, value, "an array")
    return value


def _records(value: object, where: str, *fields: str) -> Iterable[tuple[str, dict[str, object]]]:
    for index, record in enumerate(_listed(value, where)):
        yield f"{where}[{index}]", _record(record, f"{where}[{index}]", *fields)


def _key(value: object, where: str, taken: Iterable[str] = ()) -> str:
    if not _is_text(value):
        _bad(where, value, "text that is not empty")
    if value in taken:
        _bad(where, value, "a key nothing else here has")
    return value


def _whole(value: object, where: str, least: int, most: int) -> int:
    whole = type(value) is int or (type(value) is float and value.is_integer())
    if not whole or not least <= value <= most:
        _bad(where, value, f"a whole number from {least} through {most}")
    return int(value)


# Traffic weights from results so far (§2.3, §2.4, §3)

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

    def to_dict(self) -> dict[str, object]:
        """The published record."""
        return asdict(self)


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


def _basis_points(shares: list[float]) -> list[int]:
    """Whole weights that add up: rounded down, what is left to the largest remainders (§2.4)."""
    raw = [FULL * (EVEN / len(shares) + (1.0 - EVEN) * share) for share in shares]
    weights = [math.floor(value) for value in raw]
    by_remainder = sorted(range(len(raw)), key=lambda k: weights[k] - raw[k])
    for k in by_remainder[: FULL - sum(weights)]:
        weights[k] += 1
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
