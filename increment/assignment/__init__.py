"""Which arm a unit gets, from its id and a configuration. It loads neither NumPy nor SciPy, so that
a service that hands out arms starts at once; `bandit_weights` loads them when it is asked for.

The configuration and the records are the published format the JavaScript SDK reads: shares are
whole basis points, 10,000 to the whole. Section numbers are those of
docs/development/methods/assignment.md.
"""

import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from itertools import count
from typing import TYPE_CHECKING, NamedTuple, NoReturn

from increment.errors import hidden, refuse, removed

if TYPE_CHECKING:
    from increment.assignment.bandits import BanditWeights as BanditWeights
    from increment.assignment.bandits import bandit_weights as bandit_weights

__all__ = ["BanditWeights", "Compiled", "Merged", "bandit_weights", "compile", "interleave"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


FULL = 10_000
CUTOFF = 429_496 * FULL  # words from here on would favour the low buckets: drawn again (§12.1)
SURROGATE = re.compile("[\ud800-\udfff]")  # not text that UTF-8 can hold


@dataclass(frozen=True, slots=True)
class HoldoutGroup:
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
    membership: HoldoutGroup | None  # None: no holdout covers the target
    experiment: str | None
    arm: str | None  # None unless `status` is "assigned"
    status: str  # "held_out", "unallocated" (no experiment there), "not_enrolled" or "assigned"
    layer_bps: int | None  # the experiment's share of its layer; all of it for one in none
    enrollment_bps: int | None
    arm_bps: int | None

    def to_dict(self) -> dict[str, object]:
        """The published record."""
        return asdict(self)


class Draw(NamedTuple):
    """One draw: the last of `starts` that is not above the bucket says what comes next."""

    prefix: bytes  # what is hashed before the unit
    starts: tuple[int, ...]
    nexts: tuple["Draw | Assignment | HoldoutGroup", ...]


@dataclass(frozen=True, slots=True)
class Compiled:
    """A checked configuration that answers for any unit; later edits to it change nothing."""

    revision: str
    targets: Mapping[str, Draw] = field(repr=False)
    holdouts: Mapping[str, Draw] = field(repr=False)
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

    def holdout(self, holdout: str, unit: str) -> HoldoutGroup:
        """Whether a holdout keeps the unit out, whatever the target."""
        return _walk(_named("holdout", self.holdouts, holdout), _framed_unit(unit))


def _named(name: str, steps: Mapping[str, Draw | str], asked: object) -> Draw | str:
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
    """Text that UTF-8 can hold and is not empty: an id, a name or an item."""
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


def _walk(step: Draw | Assignment | HoldoutGroup, unit: bytes) -> Assignment | HoldoutGroup:
    while type(step) is Draw:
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
    key: str, ranges: Sequence[_Range], revision: str, holdout: Draw | None, *, layered: bool
) -> Draw:
    """Holdout, layer, enrollment, arm: each a draw of its own (§2.1)."""
    held, eligible = holdout.nexts if holdout else (None, None)

    def out(status: str, *rest: object, membership: HoldoutGroup | None = eligible) -> Assignment:
        experiment, arm, *rates = rest or (None,) * 5
        return Assignment(1, revision, key, membership, experiment, arm, status, *rates)

    def enter(start: int, end: int, one: _Experiment) -> Draw:
        at, rates = 0, (end - start, one.enrollment_bps)
        starts, arms = [], []
        for arm, weight in one.arms:
            starts.append(at)
            arms.append(out("assigned", one.key, arm, *rates, weight))
            at += weight
        chosen = Draw(_prefix("arm", one.key), tuple(starts), tuple(arms))
        closed = out("not_enrolled", one.key, None, *rates, None)
        return Draw(_prefix("enroll", one.key), (0, one.enrollment_bps), (chosen, closed))

    if layered:
        parts, at = [], 0
        for part in ranges:
            parts += [(at, out("unallocated")), (part.start, enter(*part))]
            at = part.end
        starts, nexts = zip(*parts, (at, out("unallocated")), strict=True)
        step = Draw(_prefix("layer", key), starts, nexts)
    else:
        step = enter(*ranges[0])
    if holdout is None:
        return step
    return Draw(holdout.prefix, holdout.starts, (out("held_out", membership=held), step))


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
) -> tuple[dict[str, Draw], dict[str, Draw]]:
    """The holdouts by key, and by the target each covers."""
    found: dict[str, Draw] = {}
    covers: dict[str, Draw] = {}
    for where, record in _records(given, "holdouts", "key", "held_out_bps", "targets"):
        key = _key(record["key"], f"{where}.key", found.keys() | targets.keys())
        spot = f"{where}.targets"
        if not _listed(record["targets"], spot):
            _bad(spot, record["targets"], "at least one target")
        rate = _whole(record["held_out_bps"], f"{where}.held_out_bps", 0, FULL)
        groups = (("held_out", rate), ("eligible", FULL - rate))
        members = tuple(HoldoutGroup(1, revision, key, *group) for group in groups)
        found[key] = Draw(_prefix("holdout", key), (0, rate), members)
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


class Placed(NamedTuple):
    """One item of a merged list: its place, its ranker, and its pair if it had one."""

    item: str
    position: int
    ranker: str | None  # None when the item was in both lists, or only one still had it
    pair: int | None


@dataclass(frozen=True, slots=True)
class Merged:
    """The list to show, and what to log for each item of it."""

    experiment: str
    request: str
    items: tuple[Placed, ...]

    @property
    def shown(self) -> tuple[str, ...]:
        return tuple(one.item for one in self.items)

    def rows(self) -> list[dict[str, object]]:
        """One row per shown item, in the columns of the log."""
        return [
            {"experiment": self.experiment, "request": self.request, **one._asdict()}
            for one in self.items
        ]


def interleave(
    experiment: str, unit: str, request: str, lists: Mapping[str, list[str] | tuple[str, ...]]
) -> Merged:
    """Merge two rankers' lists into one. The same ids and the same two lists give the same list.

    Each place where the two lists disagree is a pair, and a coin drawn from the ids decides
    which ranker's item goes first. Items already placed are skipped, so an item is shown once.
    """
    if not _is_text(experiment):
        refuse(
            "invalid_option",
            field="experiment",
            value=hidden(experiment),
            route="the experiment's key as text that is not empty, such as str(key)",
        )
    framed_unit = _framed_unit(unit)
    if not _is_text(request):
        refuse(
            "invalid_option",
            field="request",
            value=hidden(request),
            route="the request's id as text that is not empty, such as str(id)",
        )
    if not (isinstance(lists, Mapping) and len(lists) == 2):
        refuse(
            "invalid_option",
            field="lists",
            value=hidden(lists),
            route="lists={<ranker>: [<item>, ...], <ranker>: [<item>, ...]}",
            reason="a merge needs exactly two rankers",
        )
    if not all(isinstance(items, list | tuple) for items in lists.values()):
        refuse(
            "invalid_option",
            field="lists",
            value=hidden(lists),
            route="a list for each ranker, such as df['item'].to_list() or array.tolist()",
            reason="each ranker's items must be a list or a tuple",
        )
    if not (
        all(_is_text(name) for name in lists)
        and all(_is_text(one) for items in lists.values() for one in items)
    ):
        refuse(
            "invalid_option",
            field="lists",
            value=hidden(lists),
            route="text that is not empty for each name and item, such as str(item)",
            reason="each ranker's name and each item must be text that is not empty",
        )
    first, second = sorted(lists)  # code point order is UTF-8 byte order
    a, b = lists[first], lists[second]
    prefix = _prefix("interleave", experiment)
    ids = framed_unit + _framed(request.encode())
    found: list[Placed] = []
    placed: set[str] = set()
    i = j = pair = 0
    while True:
        i, j = _unplaced(a, i, placed), _unplaced(b, j, placed)
        if i == len(a) and j == len(b):
            break
        if i < len(a) and j < len(b) and a[i] != b[j]:
            below = _bucket(prefix, ids + pair.to_bytes(4, "big")) < FULL // 2
            x, y = (a[i], first), (b[j], second)
            for item, ranker in (x, y) if below else (y, x):
                found.append(Placed(item, len(found), ranker, pair))
                placed.add(item)
            pair += 1
        else:  # one list has run out, or both have the same next item
            head = a[i] if i < len(a) else b[j]
            found.append(Placed(head, len(found), None, None))
            placed.add(head)
    return Merged(experiment, request, tuple(found))


def _unplaced(items: Sequence[str], at: int, placed: set[str]) -> int:
    """The first place from `at` on whose item is not placed yet."""
    while at < len(items) and items[at] in placed:
        at += 1
    return at


if not TYPE_CHECKING:

    def __getattr__(name: str) -> object:
        """`bandit_weights` and what it returns, loaded at first use."""
        if name not in ("BanditWeights", "bandit_weights"):
            removed(__name__)(name)
        from increment.assignment import bandits

        return getattr(bandits, name)
