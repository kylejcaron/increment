"""Which of two policies would have earned more, from decisions logged under a third, fixed one.

Every decision is weighted by how much likelier a policy makes the unit's actions so far than the
logging policy did. Section numbers are those of pilot/features/logged_policy/method.md.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from datetime import time as Time
from decimal import Decimal
from numbers import Real
from types import MappingProxyType
from typing import Any, NamedTuple, NoReturn, Protocol

import numpy as np

from incr.columns import missing, open_table
from incr.errors import check_alpha, check_count, check_text, refuse
from incr.numerics import interval, p_value
from incr.tables import aligned, as_frame, as_text

FLOOR = 0.05  # the least chance the logging policy may give an action it ever takes
LEAST = 20  # units, and effective units at every decision, below which intervals miss too often
RARE = 10  # units with an uncommon reward under a policy, below which too few show what is rare
CLOSE = 1e-9  # how far a recorded probability may be from the policy's, relative to it
# The bookkeeping of a log: roles of `read` whose column may be absent under its usual name.
BOOKKEEPING = {
    "time": "decision_time",
    "closed": "reward_observation_boundary",
    "logger": "logging_policy_id",
    "version": "logging_policy_version",
    "batch": "update_batch",
}
REASONS = {
    "few_units": f"there are fewer than {LEAST} units",
    "too_uneven_weights": f"at some decision the weights leave fewer than {LEAST} effective units",
    "rare_rewards": f"under one of the policies fewer than {RARE} units have a reward other than "
    "the most common one",
}


class Policy(Protocol):
    """What a policy must have: any object of yours will do."""

    @property
    def policy_id(self) -> str: ...

    @property
    def version(self) -> str: ...

    def probability(self, action: str, context: Mapping[str, object]) -> float:
        """The chance of an action; over the log's candidates they add up to 1."""


@dataclass(frozen=True, slots=True, eq=True)
class Table:
    """A policy written out: the probabilities of the actions for each value of one context column."""

    policy_id: str
    version: str
    probabilities: Mapping[Any, Mapping[str, float]] = field(default_factory=dict)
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
    logging_policy: str | None  # its id and version, as far as the log or you said them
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
    finding: str  # "better", "worse", "inconclusive"; "unavailable" with a reason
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
    logging_policy: str | None
    update_batches: tuple[str, ...]

    def to_frame(self, backend: str | None = None) -> Any:
        """The decisions as rows: both values, and what their weights leave of the units."""
        return as_frame(self.steps, list(Step.__dataclass_fields__), backend)

    def __repr__(self) -> str:
        shown = ("target", "reference", "diff", "diff_lower", "diff_upper", "confidence")
        shown = (*shown, "p_value", "finding", "reason")
        lines = aligned(as_text([self], shown))
        if self.reason:
            lines.append(f"{self.reason}: {REASONS[self.reason]}")
        return "\n".join(lines)


def read(  # noqa: PLR0913
    log: object,
    *,
    logging: Policy | str,
    context: str | Sequence[str] = (),
    horizon: int | None = None,
    unit: str = "unit_id",
    decision: str = "decision_index",
    candidates: str = "candidate_actions",
    action: str = "chosen_action",
    propensity: str = "propensity",
    reward: str = "reward",
    time: str | None = BOOKKEEPING["time"],
    closed: str | None = BOOKKEEPING["closed"],
    logger: str | None = BOOKKEEPING["logger"],
    version: str | None = BOOKKEEPING["version"],
    batch: str | None = BOOKKEEPING["batch"],
) -> Trace:
    """Check a log and arrange it by unit and decision.

    `log` is a dataframe, or a list of mappings, with a row per decision. `logging` is the fixed
    policy the decisions were made by, or the column that holds, row by row, the probability it gave
    every candidate. `context` names the columns a policy may look at. `horizon` is the number of
    decisions of every unit; None takes the most any has. The rest name columns.

    unit : who decided or was decided for
    decision : 1, 2, ... within the unit
    candidates : the actions there were, a list or text with commas; the same in every row
    action : the one taken
    propensity : the probability it was taken with
    reward : what it earned, a number

    A log may lack the others, or None leaves one out. What is lost without
    time : the check that a unit's decisions follow each other, and `closed`
    closed : the check that no reward was closed before its decision
    logger : the check that one policy wrote the log, and that it is the one in `logging`
    version : the check that this policy was never updated
    batch : the names of the batches, which are only shown
    """
    if not isinstance(logging, str):
        _check_policy("logging", logging)
    names = (context,) if isinstance(context, str) else context
    if not isinstance(names, list | tuple) or not all(isinstance(name, str) for name in names):
        refuse("invalid_option", field="context", value=context, route="context=['<column>']")
    roles = {"unit": unit, "decision": decision, "candidates": candidates, "action": action}
    roles |= {"propensity": propensity, "reward": reward}
    roles |= {"logging": logging} if isinstance(logging, str) else {}
    noted = {"time": time, "closed": closed, "logger": logger, "version": version, "batch": batch}
    held, contexts, place = _opened(log, roles, noted, names)
    units, index = _numbered(held), held.numbers("decision")
    actions, taken = _actions(held)
    chance, earned = held.numbers("propensity"), held.numbers("reward")
    held.refuse_rows("out_of_range", "reward", ~np.isfinite(earned), "finite rewards")
    outside = ~((chance > 0.0) & (chance < 1.0))
    held.refuse_rows("inconsistent_log", "propensity", outside, "probabilities between 0 and 1")
    decided = _decided(held)
    label = _logger(held, logging)
    if isinstance(logging, str):
        law = _recorded(held, actions)
    else:
        law = _asked(logging, contexts, actions, "logging")[place]
    held.refuse_rows(
        "out_of_range",
        "logging" if isinstance(logging, str) else "propensity",
        ((law > 0.0) & (law < FLOOR)).any(axis=1),
        f"a logging policy that gives an action 0 or at least {FLOOR}",
    )
    said = law[np.arange(len(law)), taken]
    off = np.abs(said - chance) > CLOSE * np.maximum(said, chance)
    held.refuse_rows("inconsistent_log", "propensity", off, "the probability the policy gave")

    order = np.lexsort((index, units))
    many = int(units.max()) + 1
    if horizon is None:
        horizon = int(np.clip(index.max(), 1, len(index)))
    shape = many, check_count("horizon", horizon)
    whole = len(units) == many * horizon
    if not whole or (index[order].reshape(shape) != np.arange(1, horizon + 1)).any():
        details = {"units": many, "rows": len(units), "horizon": horizon}
        needs = f"decisions 1 to {horizon} of every unit, each once,"
        held.refuse("inconsistent_log", "decision", needs, details=details)
    if decided is not None:
        back = np.diff(decided[order].reshape(shape), axis=1) <= 0
        held.refuse_rows("inconsistent_log", "time", back, f"times that go up with {decision!r}")
    in_time = np.lexsort((index, units) if decided is None else (index, units, decided))
    batches = [str(held.cells["batch"][row]) for row in in_time] if "batch" in held.cells else ()
    return Trace(
        actions=actions,
        reward=earned[order].reshape(shape),
        propensity=chance[order].reshape(shape),
        action=taken[order].reshape(shape),
        law=law[order].reshape(*shape, len(actions)),
        contexts=contexts,
        context=place[order].reshape(shape),
        logging_policy=label,
        update_batches=tuple(dict.fromkeys(batches)),
    )


def compare(trace: Trace, target: Policy, reference: Policy, *, alpha: float = 0.05) -> Comparison:
    """The mean reward per decision under `target` minus that under `reference`.

    Units are independent, however their own decisions depend on each other. The interval is
    approximate and needs many units: under 20, or weights worth fewer at any decision, it is
    withheld, and so it is when fewer than 10 units have an uncommon reward, such as a purchase.
    Skewed amounts need far more. It holds for one look at a finished log.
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
        reason = "few_units"
    elif min(one.units.min(), other.units.min()) < LEAST:
        reason = "too_uneven_weights"
    elif min(_uncommon(trace.reward, chance) for chance in chances) < RARE:
        reason = "rare_rewards"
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
    side = "better" if diff > 0 else "worse"  # a reward is good by its name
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


def _uncommon(reward: np.ndarray, chance: np.ndarray) -> int:
    """The units a policy could have led to a reward other than its most common one."""
    reached = np.logical_and.accumulate(chance > 0.0, axis=1)
    values, counts = np.unique(reward[reached], return_counts=True)
    return int(((reward != values[counts.argmax()]) & reached).any(axis=1).sum())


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


class _Log(NamedTuple):
    """The columns of a log by their role in `read`."""

    names: Mapping[str, str]  # role -> column
    cells: Mapping[str, list]  # role -> Python values, none of them missing

    def refuse(
        self,
        code: str,
        role: str,
        needs: str,
        *,
        reason: str | None = None,
        details: Mapping[str, object] | None = None,
    ) -> NoReturn:
        """Refuse a column: `needs` says what belongs in it."""
        column = self.names[role]
        route = f"log=<the table with {needs} in {column!r}>"
        refuse(code, field=role, value=column, route=route, reason=reason, details=details)

    def refuse_rows(self, code: str, role: str, wrong: np.ndarray, needs: str) -> None:
        """Refuse a column with rows that are wrong, if any is."""
        if rows := int(np.count_nonzero(wrong)):
            self.refuse(code, role, needs, details={"rows": rows})

    def numbers(self, role: str) -> np.ndarray:
        """A column of numbers as floats."""
        cells = self.cells[role]
        if not all(issubclass(kind, Real | Decimal) for kind in {type(cell) for cell in cells}):
            self.refuse("not_numeric", role, "numbers")
        return np.array(cells, dtype=float)


def _opened(
    log: object, roles: Mapping[str, str], noted: Mapping[str, str | None], context: Sequence[str]
) -> tuple[_Log, tuple[Mapping[str, object], ...], np.ndarray]:
    """The log's columns, and its contexts, whose values alone may be missing."""
    if isinstance(log, list | tuple) and all(isinstance(row, Mapping) for row in log):
        present = tuple(name for name in log[0] if all(name in row for row in log)) if log else ()
        rows, take = len(log), lambda name: [_present(row[name]) for row in log]
    else:
        frame = open_table(log, "log")
        present, rows = tuple(frame.columns), len(frame)
        take = lambda name: _cells(frame[name])  # noqa: E731
    if not rows:
        route = "log=<a table with a row per decision>"
        refuse("inconsistent_log", field="log", value="no decisions", route=route)
    here = {
        role: name
        for role, name in noted.items()
        if name is not None and (name in present or name != BOOKKEEPING[role])
    }
    names = {**roles, **here}
    for role, name in [*names.items(), *(("context", name) for name in context)]:
        if name not in present:
            route = f"{role}='<one of the log's columns>'"
            refuse("unknown_column", field=role, value=name, allowed=present, route=route)
    held = _Log(names, {role: take(name) for role, name in names.items()})
    for role, cells in held.cells.items():
        gone = np.array([cell is None for cell in cells])
        needs = "a value in every row, whole units left out,"
        held.refuse_rows("missing_values", role, gone, needs)
    return held, *_contexts([take(name) for name in context], context, rows)


def _cells(column: object) -> list:
    gone = missing(column)
    cells = column.to_list()
    return (
        cells if not gone.any() else [None if no else x for x, no in zip(cells, gone, strict=True)]
    )


def _present(value: object) -> object:
    return None if isinstance(value, float) and value != value else value


def _numbered(held: _Log) -> np.ndarray:
    """A number from 0 for each unit."""
    known, cells = {}, held.cells["unit"]
    for cell in cells:
        if not _hashable(cell) or cell in ("", math.inf, -math.inf):
            held.refuse("invalid_option", "unit", "text that is not empty, or whole numbers,")
        known.setdefault(cell, len(known))
    if len({str(cell) for cell in known}) < len(known):
        reason = "two ids read the same as text"
        held.refuse("ambiguous_labels", "unit", "text", reason=reason)
    return np.array([known[cell] for cell in cells])


def _actions(held: _Log) -> tuple[tuple[str, ...], np.ndarray]:
    """The candidates, one list for the whole log, and which of them was taken in each row."""
    known = {}
    for cell in held.cells["candidates"]:
        if not isinstance(cell, str):
            row = tuple(map(str, cell)) if isinstance(cell, Iterable) else ()
            known[row] = row
        elif cell not in known:
            known[cell] = tuple(part.strip() for part in cell.split(","))
    listed = set(known.values())
    actions = next(iter(listed))
    if len(listed) > 1 or not actions or len(set(actions)) < len(actions):
        held.refuse("inconsistent_log", "candidates", "one list of different actions, every row,")
    place = {action: at for at, action in enumerate(actions)}
    read_as = {cell: place.get(str(cell), -1) for cell in {*held.cells["action"]}}
    taken = np.array([read_as[cell] for cell in held.cells["action"]])
    held.refuse_rows("inconsistent_log", "action", taken < 0, "one of the candidates")
    return actions, taken


def _decided(held: _Log) -> np.ndarray | None:
    """When each decision was made, as whole microseconds, checked against its reward's closing."""
    if "time" not in held.cells:
        return None
    read = {}
    for role in ("time", "closed"):
        read |= {role: [_moment(cell, role, held) for cell in held.cells.get(role, ())]}
    zoned = {cell.utcoffset() is not None for column in read.values() for cell in column}
    if len(zoned) > 1:
        held.refuse("inconsistent_log", "time", "a time zone on every time, or on none,")
    if True in zoned:
        read = {role: [cell.astimezone(UTC) for cell in column] for role, column in read.items()}
    decided, closed = (
        np.array([cell.replace(tzinfo=None) for cell in column], dtype="datetime64[us]")
        for column in read.values()
    )
    if "closed" in held.cells:
        early = closed < decided
        held.refuse_rows("inconsistent_log", "closed", early, "no time before the decision's")
    return decided.astype(np.int64)


def _moment(cell: object, role: str, held: _Log) -> datetime:
    if isinstance(cell, datetime):
        return cell
    if isinstance(cell, date):
        return datetime.combine(cell, Time())
    try:
        return datetime.fromisoformat(cell)
    except (TypeError, ValueError):
        held.refuse("invalid_option", role, "timestamps, dates or ISO text")


def _contexts(
    columns: Sequence[list], names: Sequence[str], rows: int
) -> tuple[tuple[Mapping[str, object], ...], np.ndarray]:
    """The different contexts, and which of them each row has: a policy is asked once for each."""
    known: dict[object, int] = {}
    found, place = [], []
    if not names:
        return ({},), np.zeros(rows, dtype=np.int64)
    for row in zip(*columns, strict=True):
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


def _logger(held: _Log, logging: Policy | str) -> str | None:
    """The one policy the log names, refused when it is not the one given."""
    given = None if isinstance(logging, str) else (str(logging.policy_id), str(logging.version))
    said = []
    for at, role in enumerate(("logger", "version")):
        found = {str(cell) for cell in held.cells.get(role, ())}
        if len(found) > 1:
            reason = "a policy that was updated while it logged is not a fixed one"
            held.refuse(
                "unsupported", role, "the units of one logging policy, one name", reason=reason
            )
        said += found
        if given and found and found != {given[at]}:
            route = f"logging=<the policy the log names: {said[-1]!r} in {held.names[role]!r}>"
            refuse("inconsistent_log", field="logging", value=_named(logging), route=route)
    return _named(logging) if given else "/".join(said) or None


def _recorded(held: _Log, actions: tuple[str, ...]) -> np.ndarray:
    """The recorded probability of every candidate in every row."""
    rows, wrong = [], []
    for cell in held.cells["logging"]:
        fits = isinstance(cell, Mapping) and {*cell} == {*actions} and _adds_up(cell.values())
        wrong.append(not fits)
        rows.append([float(cell[action]) for action in actions] if fits else [0.0] * len(actions))
    needs = f"a mapping of {', '.join(actions)} to probabilities that add up to 1"
    held.refuse_rows("inconsistent_log", "logging", np.array(wrong), needs)
    return np.array(rows)
