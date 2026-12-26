"""Which of two policies would have earned more, from decisions logged under a third, fixed one.

Every decision is weighted by how much likelier a policy makes the unit's actions so far than the
logging policy did. Section numbers are those of pilot/features/logged_policy/method.md.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from decimal import Decimal
from numbers import Real
from types import MappingProxyType
from typing import Protocol

import numpy as np

from incr.columns import missing, open_table
from incr.errors import check_alpha, check_count, check_text, refuse
from incr.numerics import interval, p_value
from incr.tables import aligned, as_frame, as_text

FLOOR = 0.05  # the least chance the logging policy may give an action it ever takes
LEAST = 20  # units, and effective units at every decision, below which intervals miss too often
CLOSE = 1e-9  # how far a recorded probability may be from the policy's, relative to it
COLUMNS = (
    "unit_id",
    "decision_index",  # 1, 2, ... within the unit
    "decision_time",
    "candidate_actions",  # a list, or text with commas; the same in every row
    "chosen_action",
    "propensity",  # the probability the action was taken with
    "reward",
    "reward_observation_boundary",  # when the reward was closed
    "logging_policy_id",
    "logging_policy_version",
    "update_batch",
)
REASONS = {
    "too_few_units": f"there are fewer than {LEAST} units",
    "too_uneven_weights": f"at some decision the weights leave fewer than {LEAST} effective units",
}


class Policy(Protocol):
    """What a policy must have: any object of yours will do."""

    policy_id: str
    version: str

    def probability(self, action: str, context: Mapping[str, object]) -> float:
        """The chance of an action; over the log's candidates they add up to 1."""


@dataclass(frozen=True, slots=True, eq=True)
class Table:
    """A policy written out: the probabilities of the actions for each value of one context column."""

    policy_id: str
    version: str
    probabilities: Mapping[object, Mapping[str, float]] = field(default_factory=dict)
    # a value of the context column -> action -> probability; an action left out has none
    default: Mapping[str, float] | None = None  # for every other value; None: there may be none
    context_key: str = "x"  # the context column

    def __post_init__(self) -> None:
        for name in ("policy_id", "version", "context_key"):
            check_text(name, getattr(self, name), "a name")
        given = self.probabilities
        try:
            pairs = given.items() if isinstance(given, Mapping) else given
            rows = {_stored(key): row for key, row in pairs}
        except (TypeError, ValueError):
            route = "probabilities={<a value of the context column>: {'<action>': 0.5, ...}}"
            refuse("invalid_option", field="probabilities", value=given, route=route)
        for key, row in rows.items():
            rows[key] = _checked(row, f"probabilities[{key!r}]")
        object.__setattr__(self, "probabilities", rows)
        if self.default is not None:
            object.__setattr__(self, "default", _checked(self.default, "default"))

    def probability(self, action: str, context: Mapping[str, object]) -> float:
        """The chance of an action in a context."""
        row, value = None, _stored(context.get(self.context_key))
        if self.context_key in context and _hashable(value):
            row = self.probabilities.get(value)
        row = self.default if row is None else row
        if row is None:
            route = "default=<the probabilities elsewhere> or a row for every value in the log"
            reason = f"the log has a context for which {self.policy_id!r} says nothing"
            value = self.context_key
            refuse("invalid_option", field="probabilities", value=value, route=route, reason=reason)
        return row.get(action, 0.0)

    def to_dict(self) -> dict[str, object]:
        """The keywords as plain data that JSON keeps: `Table(**saved)` is the same policy."""
        rows = [[key, dict(row)] for key, row in self.probabilities.items()]
        default = None if self.default is None else dict(self.default)
        return {
            "policy_id": self.policy_id,
            "version": self.version,
            "probabilities": rows,  # pairs: as an object's names, 1 and "1" would be one key
            "default": default,
            "context_key": self.context_key,
        }


@dataclass(frozen=True, slots=True, eq=False)
class Trace:
    """A log that passed every check. Arrays have a row per unit and a column per decision."""

    actions: tuple[str, ...]
    reward: np.ndarray
    propensity: np.ndarray
    action: np.ndarray  # the place in `actions` of the one taken
    law: np.ndarray  # and, along a third axis, the logging policy's probability of each action
    contexts: tuple[Mapping[str, object], ...]
    context: np.ndarray  # the place in `contexts`
    logging_policy: str  # its id and version
    update_batches: tuple[str, ...]  # in order of time


@dataclass(frozen=True, slots=True)
class Step:
    """Both policies at one decision."""

    decision: int
    target: float | None  # the mean reward at this decision
    reference: float | None
    target_units: float  # how many equally weighted units the weighted ones are worth
    reference_units: float
    target_max_weight: float  # the largest weight of a unit; infinite past the floats
    reference_max_weight: float
    min_propensity: float
    min_probability: float  # the least either policy gives an action that was taken


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Comparison:
    """The mean reward per decision of the target policy minus the reference's."""

    diff: float | None = None
    diff_lower: float | None = None
    diff_upper: float | None = None
    confidence: float
    p_value: float | None = None
    finding: str  # "higher", "lower", "inconclusive"; "unavailable" with a reason
    reason: str | None = None  # a word of REASONS
    target: float | None = None  # each policy's own mean reward per decision
    reference: float | None = None
    se: float | None = None
    df: int
    n_units: int
    horizon: int  # decisions per unit
    steps: tuple[Step, ...]
    target_policy: str
    reference_policy: str
    logging_policy: str
    update_batches: tuple[str, ...]

    def to_frame(self, backend: str | None = None) -> object:
        """The decisions as rows: both values, and what their weights leave of the units."""
        return as_frame(self.steps, list(Step.__dataclass_fields__), backend)

    def __repr__(self) -> str:
        shown = ("target", "reference", "diff", "diff_lower", "diff_upper", "confidence")
        shown = (*shown, "p_value", "finding", "reason")
        lines = aligned(as_text([self], shown))
        if self.reason:
            lines.append(f"{self.reason}: {REASONS[self.reason]}")
        return "\n".join(lines)


def read(
    log: object,
    *,
    logging: Policy | str,
    context: str | Sequence[str] = (),
    horizon: int | None = None,
) -> Trace:
    """Check a log and arrange it by unit and decision.

    `log` is a dataframe, or a list of mappings, with a row per decision and the columns COLUMNS.
    `logging` is the fixed policy the decisions were made by, or the column that holds, row by row,
    the probability it gave every candidate. `context` names the columns a policy may look at.
    `horizon` is the number of decisions of every unit; None takes the most any has.
    """
    if not isinstance(logging, str):
        _check_policy("logging", logging)
    names = (context,) if isinstance(context, str) else context
    if not isinstance(names, list | tuple) or not all(isinstance(name, str) for name in names):
        refuse("invalid_option", field="context", value=context, route="context=['<column>']")
    held = _columns(log, (*COLUMNS, *([logging] if isinstance(logging, str) else ())), names)
    unit, index = _numbered(held["unit_id"]), _numbers(held, "decision_index")
    actions, action = _actions(held)
    propensity, reward = _numbers(held, "propensity"), _numbers(held, "reward")
    _refuse_rows("out_of_range", "reward", ~np.isfinite(reward), "finite rewards")
    outside = ~((propensity > 0.0) & (propensity < 1.0))
    _refuse_rows("inconsistent_log", "propensity", outside, "probabilities between 0 and 1")
    decided, closed = _times(held["decision_time"], held["reward_observation_boundary"])
    early = closed < decided
    _refuse_rows(
        "inconsistent_log", "reward_observation_boundary", early, "no time before the decision's"
    )
    contexts, place = _contexts(held, names)
    logger = _logger(held, logging)
    if isinstance(logging, str):
        law = _recorded(held[logging], actions, logging)
    else:
        law = _asked(logging, contexts, actions, "logging")[place]
    _refuse_rows(
        "out_of_range",
        "propensity" if not isinstance(logging, str) else logging,
        ((law > 0.0) & (law < FLOOR)).any(axis=1),
        f"a logging policy that gives an action 0 or at least {FLOOR}",
    )
    taken = law[np.arange(len(law)), action]
    off = np.abs(taken - propensity) > CLOSE * np.maximum(taken, propensity)
    _refuse_rows("inconsistent_log", "propensity", off, "the probability the logging policy gave")

    order = np.lexsort((index, unit))
    units = int(unit.max()) + 1
    horizon = (
        int(np.clip(index.max(), 1, len(index)))
        if horizon is None
        else check_count("horizon", horizon)
    )
    shape = units, horizon
    whole = len(unit) == units * horizon
    if not whole or (index[order].reshape(shape) != np.arange(1, horizon + 1)).any():
        route = f"log=<the table with decisions 1 to {horizon} of every unit, each once>"
        details = {"units": units, "rows": len(unit), "horizon": horizon}
        value = "decision_index"
        refuse("inconsistent_log", field="log", value=value, route=route, details=details)
    back = np.diff(decided[order].reshape(shape), axis=1) <= 0
    _refuse_rows("inconsistent_log", "decision_time", back, "times that go up with decision_index")
    batches = [str(held["update_batch"][row]) for row in np.lexsort((index, unit, decided))]
    return Trace(
        actions=actions,
        reward=reward[order].reshape(shape),
        propensity=propensity[order].reshape(shape),
        action=action[order].reshape(shape),
        law=law[order].reshape(*shape, len(actions)),
        contexts=contexts,
        context=place[order].reshape(shape),
        logging_policy=logger,
        update_batches=tuple(dict.fromkeys(batches)),
    )


def compare(trace: Trace, target: Policy, reference: Policy, *, alpha: float = 0.05) -> Comparison:
    """The mean reward per decision under `target` minus that under `reference`.

    Units are independent, however their own decisions depend on each other. The interval is
    approximate and needs many units: under 20, or weights worth fewer at any decision, it is
    withheld. It holds for one look at a finished log.
    """
    alpha = check_alpha(alpha)
    if not isinstance(trace, Trace):
        refuse(
            "invalid_option", field="trace", value=trace, route="trace=incr.logged_policy.read(...)"
        )
    _check_policy("target", target)
    _check_policy("reference", reference)
    units, horizon = trace.reward.shape
    chances = [
        _taken(trace, policy, who) for policy, who in ((target, "target"), (reference, "reference"))
    ]
    # Rewards are centred per decision and scaled once: neither an offset nor a unit costs digits.
    centre = trace.reward.min(axis=0) / 2.0 + trace.reward.max(axis=0) / 2.0
    spread = trace.reward - centre
    size = float(np.abs(spread).max()) or 1.0
    one, other = (_weighted(trace, chance, spread / size) for chance in chances)
    reason = None
    if units < LEAST:
        reason = "too_few_units"
    elif min(one.units.min(), other.units.min()) < LEAST:
        reason = "too_uneven_weights"
    values = [centre + size * found.mean for found in (one, other)]
    columns = [*values, one.units, other.units, one.largest, other.largest]
    columns += [trace.propensity.min(axis=0), np.minimum(*chances).min(axis=0)]
    columns = [column.tolist() for column in columns]
    if reason is not None:
        columns[:2] = [[None] * horizon] * 2
    steps = tuple(Step(at, *row) for at, row in enumerate(zip(*columns, strict=True), 1))
    known = {
        "confidence": 1.0 - alpha,
        "df": units - 1,
        "n_units": units,
        "horizon": horizon,
        "steps": steps,
        "target_policy": _named(target),
        "reference_policy": _named(reference),
        "logging_policy": trace.logging_policy,
        "update_batches": trace.update_batches,
    }
    if reason is not None:
        return Comparison(finding="unavailable", reason=reason, **known)
    diff = size * float((one.mean - other.mean).mean())
    moved = (one.moved - other.moved).mean(axis=1)  # how much each unit moves the difference
    se = size * math.sqrt(units / (units - 1) * float((moved * moved).sum()))
    lower, upper = interval(diff, se, units - 1, alpha / 2.0)
    p = p_value(diff / se, units - 1, "two-sided") if se else float(diff == 0.0)
    side = "higher" if diff > 0 else "lower"
    return Comparison(
        diff=diff,
        diff_lower=lower,
        diff_upper=upper,
        p_value=p,
        finding=side if p < alpha else "inconclusive",
        target=float((values[0] / horizon).sum()),
        reference=float((values[1] / horizon).sum()),
        se=se,
        **known,
    )


@dataclass(frozen=True, slots=True)
class _Weighted:
    """One policy at every decision, on the scaled rewards."""

    mean: np.ndarray
    units: np.ndarray  # the effective number (§2.4)
    largest: np.ndarray  # the largest weight
    moved: np.ndarray  # by unit and decision: its part in the mean, less the mean's (§2.5)


def _weighted(trace: Trace, chance: np.ndarray, reward: np.ndarray) -> _Weighted:
    """The weighted mean at each decision; weights are kept relative to the largest (§2.3)."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log = np.cumsum(np.log(chance) - np.log(trace.propensity), axis=1)
        top = log.max(axis=0)
        weight = np.exp(log - top)  # NaN where every weight is 0, and then no unit is left
        total = weight.sum(axis=0)
        units = np.where(total > 0.0, total**2 / (weight * weight).sum(axis=0), 0.0)
        share = np.where(total > 0.0, weight / total, 0.0)
        largest = np.exp(top)
    mean = (share * reward).sum(axis=0)
    return _Weighted(mean, units, largest, share * (reward - mean))


def _taken(trace: Trace, policy: Policy, who: str) -> np.ndarray:
    """A policy's probability of every action taken; it may take none the log could not hold (§2.1)."""
    law = _asked(policy, trace.contexts, trace.actions, who)[trace.context]
    never = (law > 0.0) & (trace.law <= 0.0)
    if never.any():
        actions = [trace.actions[at] for at in np.flatnonzero(never.any(axis=(0, 1)))]
        route = f"{who}=<a policy that never takes {', '.join(map(repr, actions))} there>"
        reason = "the logging policy never took it in those contexts, so no reward of it is known"
        details = {"decisions": int(never.any(axis=2).sum())}
        value = _named(policy)
        refuse("unsupported", field=who, value=value, route=route, reason=reason, details=details)
    return np.take_along_axis(law, trace.action[..., None], axis=2)[..., 0]


# Policies


def _check_policy(who: str, policy: object) -> None:
    if not all(hasattr(policy, name) for name in ("policy_id", "version", "probability")):
        route = f"{who}=incr.logged_policy.Table(...) or an object with policy_id, version and "
        route += "probability(action, context)"
        refuse("invalid_option", field=who, value=policy, route=route)


def _named(policy: Policy) -> str:
    return f"{policy.policy_id}/{policy.version}"


def _asked(
    policy: Policy, contexts: Sequence[Mapping[str, object]], actions: Sequence[str], who: str
) -> np.ndarray:
    """What a policy says of every action in every context, refused unless each row adds up to 1."""
    rows = [[policy.probability(action, one) for action in actions] for one in contexts]
    for row in rows:
        if not _adds_up(row):
            route = f"{who}=<a policy whose probabilities of {', '.join(actions)} add up to 1>"
            refuse("invalid_option", field=who, value=_named(policy), route=route)
    return np.array(rows, dtype=float)


def _checked(row: object, where: str) -> dict[str, float]:
    """A row of a table: action to probability."""
    if not isinstance(row, Mapping) or not _adds_up(row.values()):
        route = f"{where}: {{'<action>': <probability>, ...}} that adds up to 1"
        refuse("invalid_option", field=where, value=row, route=route)
    return {str(action): float(chance) for action, chance in row.items()}


def _adds_up(row: Iterable[object]) -> bool:
    """Whether the values are probabilities that add up to 1."""
    row = list(row)
    if not all(isinstance(chance, Real | Decimal) and 0 <= chance <= 1 for chance in row):
        return False
    return abs(math.fsum(row) - 1.0) <= 1e-12


# The log


def _columns(log: object, needed: Sequence[str], free: Sequence[str]) -> dict[str, list]:
    """Columns as Python values, None where missing, which only those of the context may be."""
    wanted = tuple(dict.fromkeys((*needed, *free)))
    if isinstance(log, list | tuple) and all(isinstance(row, Mapping) for row in log):
        present = set.intersection(*map(set, log)) if log else set(wanted)
        rows, take = len(log), lambda name: [_present(row[name]) for row in log]
    else:
        frame = open_table(log, "log")
        present, rows = set(frame.columns), len(frame)
        take = lambda name: _cells(frame[name])  # noqa: E731
    for name in wanted:
        if name not in present:
            route = f"log=<the table with a column {name!r}>"
            refuse("unknown_column", field="log", value=name, route=route)
    if not rows:
        route = "log=<a table with a row per decision>"
        refuse("inconsistent_log", field="log", value="no decisions", route=route)
    held = {name: take(name) for name in wanted}
    for name in needed:
        gone = np.array([value is None for value in held[name]])
        _refuse_rows("missing_values", name, gone, "a value in every row; leave out whole units")
    return held


def _cells(column: object) -> list:
    gone = missing(column)
    cells = column.to_list()
    return (
        cells if not gone.any() else [None if no else x for x, no in zip(cells, gone, strict=True)]
    )


def _present(value: object) -> object:
    return None if isinstance(value, float) and value != value else value


def _refuse_rows(code: str, column: str, wrong: np.ndarray, needs: str) -> None:
    if rows := int(np.count_nonzero(wrong)):
        route = f"log=<the table with {needs} in {column!r}>"
        refuse(code, field="log", value=column, route=route, details={"rows": rows})


def _numbered(cells: Sequence[object]) -> np.ndarray:
    """A number from 0 for each unit."""
    known = {}
    for cell in cells:
        if not _hashable(cell) or cell in ("", math.inf, -math.inf):
            route = "log=<the table with 'unit_id' as text that is not empty, or whole numbers>"
            refuse("invalid_option", field="log", value="unit_id", route=route)
        known.setdefault(cell, len(known))
    if len({str(cell) for cell in known}) < len(known):
        reason = "two ids read the same as text"
        route = "log=<the table with 'unit_id' as text>"
        refuse("ambiguous_labels", field="log", value="unit_id", route=route, reason=reason)
    return np.array([known[cell] for cell in cells])


def _numbers(held: Mapping[str, list], name: str) -> np.ndarray:
    cells = held[name]
    if not all(issubclass(kind, Real | Decimal) for kind in {type(cell) for cell in cells}):
        route = f"log=<the table with {name!r} as numbers>"
        refuse("not_numeric", field="log", value=name, route=route)
    return np.array(cells, dtype=float)


def _actions(held: Mapping[str, list]) -> tuple[tuple[str, ...], np.ndarray]:
    """The candidates, one list for the whole log, and which of them was taken in each row."""
    known, name = {}, "candidate_actions"
    for cell in held[name]:
        if not isinstance(cell, str):
            row = tuple(map(str, cell)) if isinstance(cell, Iterable) else ()
            known[row] = row
        elif cell not in known:
            known[cell] = tuple(part.strip() for part in cell.split(","))
    listed = set(known.values())
    actions = next(iter(listed))
    if len(listed) > 1 or not actions or len(set(actions)) < len(actions):
        route = f"log=<the table with one list of different actions in every row of {name!r}>"
        refuse("inconsistent_log", field="log", value=name, route=route)
    place = {action: at for at, action in enumerate(actions)}
    read_as = {cell: place.get(str(cell), -1) for cell in {*held["chosen_action"]}}
    taken = np.array([read_as[cell] for cell in held["chosen_action"]])
    _refuse_rows("inconsistent_log", "chosen_action", taken < 0, "one of the candidates")
    return actions, taken


def _times(*columns: Sequence[object]) -> list[np.ndarray]:
    """Columns of moments as whole microseconds; all with a time zone, or none."""
    read = [[_moment(cell) for cell in column] for column in columns]
    zoned = {cell.utcoffset() is not None for column in read for cell in column}
    if len(zoned) > 1:
        route = "log=<the table with a time zone on every time, or on none>"
        refuse("inconsistent_log", field="log", value="decision_time", route=route)
    if True in zoned:
        read = [[cell.astimezone(UTC) for cell in column] for column in read]
    read = [[cell.replace(tzinfo=None) for cell in column] for column in read]
    return [np.array(column, dtype="datetime64[us]").astype(np.int64) for column in read]


def _moment(cell: object) -> datetime:
    if isinstance(cell, datetime):
        return cell
    if isinstance(cell, date):
        return datetime.combine(cell, time())
    try:
        return datetime.fromisoformat(cell)
    except (TypeError, ValueError):
        route = "log=<the table with its times as timestamps, dates or ISO text>"
        refuse("invalid_option", field="log", value="decision_time", route=route)


def _contexts(
    held: Mapping[str, list], names: Sequence[str]
) -> tuple[tuple[Mapping[str, object], ...], np.ndarray]:
    """The different contexts, and which of them each row has: a policy is asked once for each."""
    known: dict[object, int] = {}
    found, place = [], []
    if not names:
        return ({},), np.zeros(len(held["unit_id"]), dtype=np.int64)
    for row in zip(*(held[name] for name in names), strict=True):
        values = tuple(map(_stored, row))
        key = tuple((type(value), value) for value in values)  # 1 and True are not one context
        if not _hashable(key):
            key = len(place), "a row of its own"
        if key not in known:
            known[key] = len(found)
            found.append(MappingProxyType(dict(zip(names, values, strict=True))))
        place.append(known[key])
    return tuple(found), np.array(place)


def _stored(value: object) -> object:
    """A context's value as a table can be asked for it: lists as tuples, NumPy's numbers as own."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, list | tuple):
        return tuple(map(_stored, value))
    return frozenset(map(_stored, value)) if isinstance(value, set | frozenset) else value


def _hashable(value: object) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _logger(held: Mapping[str, list], logging: Policy | str) -> str:
    """The one policy the log names, refused when it is not the one given."""
    pairs = {*zip(held["logging_policy_id"], held["logging_policy_version"], strict=True)}
    if len(pairs) > 1:
        reason = "a policy that was updated while it logged is not a fixed one"
        route = "log=<the units decided under one version of the logging policy>"
        value = "logging_policy_version"
        refuse("unsupported", field="log", value=value, route=route, reason=reason)
    name, version = pairs.pop()
    if not isinstance(logging, str) and (str(name), str(version)) != (
        logging.policy_id,
        logging.version,
    ):
        route = f"logging=<the policy {name!r}, version {version!r}, that the log names>"
        refuse("inconsistent_log", field="logging", value=_named(logging), route=route)
    return f"{name}/{version}"


def _recorded(cells: Sequence[object], actions: tuple[str, ...], column: str) -> np.ndarray:
    """The recorded probability of every candidate in every row."""
    rows, wrong = [], []
    for cell in cells:
        fits = isinstance(cell, Mapping) and {*cell} == {*actions} and _adds_up(cell.values())
        wrong.append(not fits)
        rows.append([float(cell[action]) for action in actions] if fits else [0.0] * len(actions))
    needs = f"a mapping of {', '.join(actions)} to probabilities that add up to 1"
    _refuse_rows("inconsistent_log", column, np.array(wrong), needs)
    return np.array(rows)
