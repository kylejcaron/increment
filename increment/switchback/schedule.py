"""The schedule of a switchback: declared from a log, drawn from a seed, and what it realised."""

import hashlib
import itertools
import math
import struct
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from fractions import Fraction
from typing import Any, ClassVar

import narwhals as nw
import numpy as np
from narwhals.dependencies import is_ibis_table

from increment.columns import open_table
from increment.design import label
from increment.errors import check_count, check_text, keep, refuse
from increment.switchback import declare
from increment.switchback.declare import Declared, arm_label, check_law, chosen, named
from increment.switchback.numeric import accepted_counts
from increment.switchback.panel import check_quotas, coded, labels, need, numbered, on_roster
from increment.switchback.types import Law, Panel
from increment.tables import library

COLUMNS = ("unit", "cycle", "period", "arm", "step", "time")
ATTEMPTS = 100
WORD = 2**64
# The published procedures a draw follows; their names are part of what is hashed (§8).
PROCEDURE = "increment.switchback.schedule.v1"
SEVERAL_ARMS = "increment.switchback.multi_arm_schedule.v1"
SEVERAL_ARMS_WINDOW = "increment.switchback.multi_arm_window.v1"


# The declaration


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Schedule:
    """Which arm every unit had in every cycle and period: the `design=` of a switchback.

    `draw` makes one. For a schedule you did not draw, `log` has a row with the arm of every unit,
    cycle and period, and `units` and `cycles` say what it should hold. The log and the units may be
    tables of a warehouse; they are read here, once. Without a log the analysed table itself carries
    the arm, and must then have a row for every step.
    """

    law: Declared
    log: object = field(default=None, repr=False)  # a table, or codes as in `arms`
    _: KW_ONLY
    control: str
    units: object = field(default=None, repr=False)  # labels, or a table with the unit column
    cycles: int | None = None  # that each unit runs, numbered from 0
    unit: str = "unit"  # the columns of the log and, but for `arm`, of the analysed table
    cycle: str = "cycle"
    period: str = "period"
    arm: str = "arm"
    step: str = "step"  # of the analysed table, numbered from 0 within each period
    time: str | None = None  # of timed events; it replaces cycle, period and step there
    seed: int | None = None  # of a drawn schedule
    attempts: int | None = None  # draws it took to find one that can be analysed
    named: Law | None = field(default=None, init=False, repr=False)  # None: no log read yet
    arms: np.ndarray | None = field(default=None, init=False, repr=False)  # as in `Panel.arms`

    kind: ClassVar[str] = "switchback"

    def __post_init__(self) -> None:
        check_law(self.law)
        keep(self, control=arm_label("control", self.control))
        self._check_columns()
        named(self.law, self.control)
        for name in ("log", "units"):
            if is_ibis_table(getattr(self, name)):
                keep(self, **{name: getattr(self, name).to_pyarrow()})
        given = {"units": self.units, "cycles": self.cycles}
        if self.log is None:
            for name, value in given.items():
                if value is not None:
                    reason = "without a log the analysed table says how many there are"
                    route = f"log=<the arms by unit, cycle and period> or without {name}="
                    refuse(
                        "conflicting_option", field=name, value=value, route=route, reason=reason
                    )
            if self.law.first_step is not None:
                reason = "events alone do not say which arm a period without one had"
                route = "log=<the arms by unit, cycle and period>"
                refuse("missing_option", field="log", value=None, route=route, reason=reason)
            return
        for name, value in given.items():
            if value is None:
                reason = "a log cannot show what it lacks"
                route = {"units": "units=['<unit>']", "cycles": "cycles=<how many each unit runs>"}
                refuse("missing_option", field=name, value=None, route=route[name], reason=reason)
        keep(self, cycles=check_count("cycles", self.cycles))
        if self.law.first_step is not None:
            self.law.ends(self.cycles)
        self._read_log()

    def _check_columns(self) -> None:
        """Every column named by text and once, and a time column exactly under a calendar."""
        names = [getattr(self, role) for role in COLUMNS]
        dated = self.law.first_step is not None
        if dated != (self.time is not None):
            reason = "timed events need a law that says when its first step begins, and the reverse"
            route = (
                "time='<the time column>'" if dated else "a law with first_step= or without time="
            )
            code = "missing_option" if dated else "conflicting_option"
            refuse(code, field="time", value=self.time, route=route, reason=reason)
        used = names[:4] + (names[5:] if dated else names[4:5])
        for role, name in zip(COLUMNS, names, strict=True):
            if name in used:
                check_text(role, name)
        for role, name in zip(COLUMNS, names, strict=True):
            if used.count(name) > 1:
                route, reason = f"{role}='<another column>'", "one column cannot be two of these"
                refuse("conflicting_option", field=role, value=name, route=route, reason=reason)

    def _read_log(self) -> None:
        """Keep the roster, the arms and the law with its arms named (§1.4 rule 1)."""
        units = self.units
        if hasattr(units, "columns"):
            table = open_table(units, "units")
            need(table, [self.unit], "units")
            units = table[self.unit].to_list()
        keep(self, units=roster(units))
        shape = len(self.units), self.cycles, self.law.periods
        if isinstance(self.log, np.ndarray):  # drawn, or saved: a log of our own making
            keep(self, arms=self.log.reshape(shape), named=named(self.law, self.control), log=None)
            return
        log = open_table(self.log, "log")
        optional = [self.period] if self.law.periods == 1 else []
        columns = [self.unit, self.cycle, self.period, self.arm]
        need(log, [name for name in columns if name not in optional], "log")
        place = self.log_places(log)
        gone = log[self.arm].is_null().to_numpy()
        lacking = np.ones(math.prod(shape), bool)
        lacking[place[~gone]] = False
        check_whole(lacking.reshape(shape), self.units)
        found, arm = labels(log[self.arm], "arm")
        law = self.resolved(found)
        arms = np.empty(math.prod(shape), np.int8)
        arms[place] = coded(found, law)[arm]
        check_quotas(law, arms.reshape(shape))
        keep(self, arms=arms.reshape(shape), named=law)

    def log_places(self, log: nw.DataFrame) -> np.ndarray:
        """The place of each row of the log among all periods; each at most once."""
        unit = on_roster(log[self.unit], self.units, "invalid_schedule", "log")
        cycle = numbered(log[self.cycle], "cycle")
        period = np.zeros_like(cycle)
        if self.period in log.columns:
            period = numbered(log[self.period], "period")
        off = (cycle < 0) | (cycle >= self.cycles) | (period < 0)
        off |= period >= self.law.periods
        place = (unit * self.cycles + cycle) * self.law.periods + period
        check_log(int(off.sum()), len(place) - len(np.unique(place)))
        return place

    def resolved(self, found: Sequence[str]) -> Law:
        """The law with its arms named, from the labels of a table where it does not say (§1.5)."""
        if declare.names_its_arms(self.law):
            return named(self.law, self.control)
        others = [name for name in found if name != self.control]
        if len(others) != 1:
            reason = "the schedule must have exactly one arm beside control under this law"
            route = "the arm labels corrected, or a law that names its treatment arms"
            value = len(others)
            refuse("invalid_schedule", field="arm", value=value, route=route, reason=reason)
        return named(self.law, self.control, others[0])

    @property
    def declares(self) -> dict[str, str]:
        """The keywords of `analyze` that the schedule already answers."""
        return {"unit": self.unit, "arm": self.arm, "control": self.control}

    def places(self) -> dict[str, str]:
        """The columns that place a row of steps on the schedule."""
        return {"cycle": self.cycle, "period": self.period, "step": self.step}

    def required(self) -> list[str]:
        """The columns the analysed table must have to be placed on the schedule."""
        if self.time is not None:
            return [self.unit, self.time]
        single = self.law.periods == 1  # one period per window needs no number, one step neither
        names = [self.unit, self.cycle, *([] if single else [self.period])]
        return names if single and self.law.steps == 1 else [*names, self.step]

    def to_frame(self, backend: str | None = None) -> Any:
        """The schedule as a table: unit, cycle, period and arm, and on a calendar when each
        period starts and ends. `backend` is "polars", "pandas" or "pyarrow".
        """
        if self.arms is None:
            route = "a schedule that was drawn, or whose log is a table in memory"
            refuse("unsupported", field="log", value=None, route=route)
        backend = library(backend)
        shape = self.arms.shape
        unit, cycle, period = (place.ravel() for place in np.indices(shape))
        arms = np.array([self.named.control, *self.named.treatments], object)
        columns = {
            self.unit: np.array(self.units, object)[unit].tolist(),
            self.cycle: cycle,
            self.period: period,
            self.arm: arms[self.arms.ravel()].tolist(),
        }
        numbers = isinstance(self.units[0], int)
        kinds = [nw.Int64 if numbers else nw.String, nw.Int64, nw.Int64, nw.String]
        if self.law.first_step is not None:
            span = self.law.step_length * self.law.steps
            edges = [self.law.first_step + span * i for i in range(math.prod(shape[1:]) + 1)]
            at = (cycle * shape[2] + period).tolist()
            columns["period_start"] = [edges[i] for i in at]
            columns["period_end"] = [edges[i + 1] for i in at]
            kinds += [nw.Datetime("us", "UTC")] * 2
        schema = dict(zip(columns, kinds, strict=True))
        return nw.from_dict(columns, schema=schema, backend=backend).to_native()

    def __repr__(self) -> str:
        """The law, how much it covers and what was chosen: the arms are in `to_frame()`."""
        said = [repr(self.law)]
        if isinstance(self.units, tuple):
            said.append(f"{len(self.units):,} unit{'s' * (len(self.units) != 1)}")
        if self.cycles is not None:
            said.append(f"{self.cycles:,} cycle{'s' * (self.cycles != 1)}")
        if self.arms is not None and self.law.name == "coin":
            panel = Panel(self.named, self.units, self.cycles, self.arms)
            left = max(int((~kept(panel, arm)).sum()) for arm in self.named.treatments)
            said += [f"{left:,} unit{'s' * (left != 1)} with too few windows"] * (left > 0)
        return f"Schedule({', '.join([*said, *chosen(self, 'law', 'cycles', 'attempts')])})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Schedule):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    __hash__ = None

    def to_dict(self) -> dict[str, object]:
        """The schedule as plain data: of its log the arms, not the other columns."""
        found = {name: getattr(self, name) for name in ("control", "cycles", "seed", "attempts")}
        found |= {role: getattr(self, role) for role in COLUMNS}
        if self.arms is not None:
            treatments = list(self.named.treatments)
            found |= {"units": list(self.units), "log": self.arms.tolist(), "arms": treatments}
        found = {name: value for name, value in found.items() if value is not None}
        return found | {"kind": self.kind, "law": self.law.to_dict()}


def from_dict(saved: Mapping[str, object]) -> Schedule:
    """The schedule `Schedule.to_dict` described."""
    given = {name: value for name, value in saved.items() if name not in ("kind", "arms")}
    given["law"] = declare.from_dict(given["law"])
    if "arms" in saved:
        given["log"] = np.array(given["log"], np.int8)
    found = Schedule(**given)
    if "arms" in saved:
        keep(found, named=named(found.law, found.control, saved["arms"][0]))
    return found


def roster(units: object) -> tuple[str, ...] | tuple[int, ...]:
    """The units in the order of their labels as text; whole numbers stay numbers."""
    several = isinstance(units, Iterable) and not isinstance(units, str)
    given = list(units) if several and not hasattr(units, "columns") else []
    texts = [label(unit) for unit in given]
    if not texts or not all(texts) or len(set(texts)) < len(texts):
        route = "units=['<unit>', '<another unit>'], or their whole numbers"
        reason = "each unit has a label of its own, and none is empty"
        value = len(texts) or units
        refuse("invalid_option", field="units", value=value, route=route, reason=reason)
    texts = sorted(texts)
    numbers = all(text.isdecimal() for text in texts) and not any(isinstance(u, str) for u in given)
    return tuple(map(int, texts)) if numbers else tuple(texts)


def check_log(off: int, repeated: int) -> None:
    """Refuse a log with rows off the declared cycles and periods, or with repeated ones."""
    if off or repeated:
        reason = "the log leaves the declared cycles or periods, or repeats one of them"
        route = "log=<one row per declared unit, cycle and period>"
        details = {"off_schedule": off, "repeated": repeated}
        value = off + repeated
        refuse(
            "invalid_schedule",
            field="log",
            value=value,
            route=route,
            reason=reason,
            details=details,
        )


def check_whole(lacking: np.ndarray, units: Sequence[object]) -> None:
    """Refuse a log that does not say the arm of every period; `lacking` marks the ones it omits."""
    if lacking.any():
        unit, cycle, period = map(int, np.argwhere(lacking)[0])
        more = f", and of {lacking.sum() - 1:,} more periods" if lacking.sum() > 1 else ""
        reason = f"it lacks the arm of {units[unit]!r} in cycle {cycle}, period {period}{more}"
        route = "log=<the arm of every unit, cycle and period>"
        details = {"unit": unit, "cycle": cycle, "period": period}
        value = int(lacking.sum())
        refuse(
            "missing_assignment",
            field="log",
            value=value,
            route=route,
            reason=reason,
            details=details,
        )


# What it realised


def draws(panel: Panel) -> np.ndarray:
    """The independent draws, one row of arms each: per cycle when shared, else per unit-cycle."""
    arms = panel.arms[:1] if panel.law.shared else panel.arms
    return arms.reshape(-1, panel.law.periods)


def split_fits(law: Law, first: np.ndarray, draws: int) -> np.ndarray:
    """Where the control-first count lies among the counts the split check accepts (§2.2)."""
    least, greatest = accepted_counts(draws, law.probability_ct)
    return (first >= least) & (first <= greatest)


def both_orders(first: np.ndarray, draws: int) -> np.ndarray:
    """Where a shared schedule runs both orders in some cycle (§2.2)."""
    return (first > 0) & (first < draws)


def unsupported(treated: np.ndarray, control: np.ndarray, draws: int) -> np.ndarray:
    """Where the pair is held in some draw, and the arm or control is always or never drawn there:
    counts of draws per position, shape (..., periods) (§2.2)."""
    single = (treated == 0) | (treated == draws) | (control == 0) | (control == draws)
    return (treated + control > 0) & single


def admitted(
    law: Law,
    first: np.ndarray | None,
    treated: np.ndarray | None,
    control: np.ndarray | None,
    draws: int,
) -> np.ndarray:
    """Whether each candidate schedule passes the checks its law applies, from its summaries."""
    if law.paired:
        fits = split_fits(law, first, draws)
        return fits & both_orders(first, draws) if law.shared else fits
    return ~unsupported(treated, control, draws).any(-1)


def unsupported_positions(panel: Panel, arm: str) -> list[int]:
    """Positions of the cycle the pair holds in some draw, where one of the two is always or
    never drawn (§2.2)."""
    rows, code = draws(panel), panel.law.treatments.index(arm) + 1
    treated, control = (rows == code).sum(axis=0), (rows == 0).sum(axis=0)
    return np.flatnonzero(unsupported(treated, control, len(rows))).tolist()


def windows(panel: Panel, arm: str) -> np.ndarray:
    """How many windows of an arm each unit has."""
    return panel.holds(arm).sum(axis=(1, 2))


def kept(panel: Panel, arm: str) -> np.ndarray:
    """Which units have at least two windows of the arm and two of control (§2.5)."""
    return (windows(panel, arm) >= 2) & (windows(panel, panel.law.control) >= 2)


def counts(panel: Panel, arm: str) -> dict[str, int]:
    """What one comparison rests on: the extra columns of its rows, and of `check` (§9, §11)."""
    law, units = panel.law, len(panel.units)
    found = {"units": units, "cycles": units * panel.cycles}
    if law.paired:
        first = int((draws(panel)[:, 0] == 0).sum())
        found |= {"control_first": first, "treatment_first": len(draws(panel)) - first}
    elif law.coin:
        keeps = kept(panel, arm)
        pair = {"control": windows(panel, law.control), "treatment": windows(panel, arm)}
        rows = slice(0, 1) if law.shared else slice(None)
        found |= {f"windows_{name}": int(n[rows][keeps[rows]].sum()) for name, n in pair.items()}
        found |= {f"assigned_{name}": int(n[rows].sum()) for name, n in pair.items()}
        in_pair = found["windows_control"] + found["windows_treatment"]
        found |= {"units": int(keeps.sum()), "units_left_out": units - int(keeps.sum())}
        found["cycles"] = in_pair * units if law.shared else in_pair
        if len(law.treatments) == 1:  # every window is one of the two arms'
            found["cycles"] = found["units"] * panel.cycles
    if law.shared:
        several = law.coin and len(law.treatments) > 1 and found["units"]
        found["blocks"] = in_pair if several else panel.cycles
    return found


def admit(panel: Panel) -> None:
    """Refuse a panel whose units or realised schedule cannot carry the analysis (§2.2, §6)."""
    law = panel.law
    check_units(law, len(panel.units))
    fault = _fault(panel)
    if fault is not None:
        code, value, reason, route = fault
        refuse(code, field="design", value=value, route=route, reason=reason)
    if law.coin and len(law.treatments) > 1:
        for arm in law.treatments:
            if not (panel.holds(arm) | panel.holds(law.control)).any():
                reason, route = "no window has this arm or control", "a law without this arm"
                refuse("unsupported_schedule", field="arm", value=arm, route=route, reason=reason)


def check_units(law: Law, units: int) -> None:
    """Refuse a single unit where units are what is independent: it can never be analysed."""
    if units < 2 and not law.shared and not law.coin:
        reason = "each unit draws its own schedule, so units are what is independent"
        route = "two or more units, a law with shared=True, or a Coin"
        refuse("too_few_units", field="units", value=units, route=route, reason=reason)


def _fault(panel: Panel) -> tuple[str, object, str, str] | None:
    """The first rule the realised schedule breaks: code, value, reason, route."""
    law, rows, n = panel.law, draws(panel), len(draws(panel))
    if law.shared and (panel.arms != panel.arms[:1]).any():
        cycle = int(np.argwhere(panel.arms != panel.arms[:1])[0][1])
        reason = f"the units of a shared schedule differ in cycle {cycle}"
        return "invalid_schedule", cycle, reason, "a law with shared=False, or the arms corrected"
    if law.paired:
        first = int((rows[:, 0] == 0).sum())
        shown = f"{first} of {n} control first"
        if not split_fits(law, np.array([first]), n)[0]:
            reason = f"orders drawn with probability={law.probability_ct} do not split like this"
            return "implausible_split", shown, reason, "the probability the schedule was drawn with"
        if law.shared and not both_orders(np.array([first]), n)[0]:
            reason = "every cycle runs the same order, so nothing tells the arms from the periods"
            route = "more cycles, or a probability nearer 0.5"
            return "unsupported_schedule", shown, reason, route
    elif len(law.treatments) == 1:
        (arm,) = law.treatments
        if not law.coin and (positions := unsupported_positions(panel, arm)):
            reason = f"at positions {positions} of the cycle one arm always or never occurs"
            route = "a schedule with both arms at every position, such as one from draw"
            return "unsupported_schedule", str(positions), reason, route
        if law.coin and not kept(panel, arm).any():
            reason = "no unit has two treated and two control windows"
            return "unsupported_schedule", panel.cycles, reason, "more windows per unit"
    return None


@dataclass(frozen=True, slots=True)
class Realized:
    """What a schedule realised, read from the data without an outcome (§9)."""

    units: int  # in the roster
    cycles: int  # of each unit
    arms: Mapping[str, Mapping[str, int]]  # treatment arm -> what its comparison rests on
    events_before: int | None = None  # events before the first step; None without a time column
    events_after: int | None = None  # and after the last


def check(data: object, *, design: Schedule) -> Realized:
    """What the schedule realised in the data, before an outcome is read.

    It refuses whatever `incr.analyze` would refuse of the schedule and of where rows lie on it.
    """
    from increment.switchback.api import panel_of

    panel = panel_of(data, design, ())
    before, after = panel.outside or (None, None)
    arms = {arm: counts(panel, arm) for arm in panel.law.treatments}
    return Realized(len(panel.units), panel.cycles, arms, before, after)


# Drawing (§8)


def draw(
    law: Declared,
    *,
    units: Iterable[str | int],
    cycles: int,
    seed: int,
    control: str,
    unit: str = "unit",
    cycle: str = "cycle",
    period: str = "period",
    arm: str = "arm",
    step: str = "step",
    time: str | None = None,
) -> Schedule:
    """Draw the arm of every unit, cycle and period: the same seed gives the same schedule.

    A schedule that could not be analysed is drawn again, and a design whose every schedule is one
    is refused. The column names are those of the
    schedule's table and, but for `arm`, of the table to be analysed.
    """
    check_law(law)
    names, cycles = roster(units), check_count("cycles", cycles)
    if check_count("seed", seed, least=0) >= 2**63:
        route = "seed=<a whole number below 2**63>"
        refuse("out_of_range", field="seed", value=seed, route=route)
    law_named = named(law, arm_label("control", control))
    check_units(law_named, len(names))
    arms, attempts = _drawn(law_named, tuple(map(label, names)), cycles, int(seed))
    return Schedule(
        law,
        arms,
        control=control,
        units=names,
        cycles=cycles,
        unit=unit,
        cycle=cycle,
        period=period,
        arm=arm,
        step=step,
        time=time,
        seed=int(seed),
        attempts=attempts,
    )


def _drawn(law: Law, units: tuple[str, ...], cycles: int, seed: int) -> tuple[np.ndarray, int]:
    """The arms of the first attempt that can be analysed, and which attempt it was."""
    several = len(law.treatments) > 1
    if law.treated_periods and arrangements(law) > WORD:
        reason = "a cycle has more possible orders than one draw can address"
        route = "fewer periods per cycle, or fewer arms"
        refuse("too_many_orders", field="periods", value=law.periods, route=route, reason=reason)
    procedure = SEVERAL_ARMS_WINDOW if law.coin else SEVERAL_ARMS
    stream = {"procedure": procedure if several else PROCEDURE, "seed": seed, "law": law}
    for attempt in range(ATTEMPTS):
        blocks = [
            [
                _cycle(law, _words(**stream, label=label, cycle=c, attempt=attempt))
                for c in range(cycles)
            ]
            for label in ([""] if law.shared else units)
        ]
        shape = len(units), cycles, law.periods
        arms = np.broadcast_to(np.array(blocks, np.int8), shape)
        panel = Panel(law, units, cycles, arms)
        if _fault(panel) is None and not (several and _pair_unsupported(panel)):
            return arms, attempt + 1
    reason = f"none of {ATTEMPTS} schedules drawn gave every arm support against control"
    route = "more cycles or more units"
    refuse("unsupported_schedule", field="seed", value=seed, route=route, reason=reason)


def _pair_unsupported(panel: Panel) -> bool:
    """Whether some treatment arm of several cannot be compared with control."""
    if panel.law.coin:
        return any(not kept(panel, arm).any() for arm in panel.law.treatments)
    return any(unsupported_positions(panel, arm) for arm in panel.law.treatments)


def _words(
    *, procedure: str, seed: int, law: Law, label: str, cycle: int, attempt: int
) -> Iterator[int]:
    """The 64-bit words of one cycle's draw, counter 0, 1, 2, ...

    A word is the first 8 bytes, big-endian, of SHA-256 over the procedure's name, a zero byte, the
    seed as text, the scheme and the label (each after its 4-byte length), then the cycle
    (8 bytes), the attempt (4) and the counter (4).
    """
    head = procedure.encode() + b"\x00"
    for text in (str(seed), law.scheme, label):
        head += struct.pack(">I", len(text.encode())) + text.encode()
    for counter in itertools.count():
        digest = hashlib.sha256(head + struct.pack(">QII", cycle, attempt, counter)).digest()
        yield int.from_bytes(digest[:8], "big")


def _cycle(law: Law, words: Iterator[int]) -> tuple[int, ...]:
    """One cycle's arms, as codes, from its words."""
    if law.paired:  # a word is a point of [0, 1), compared exactly
        first = Fraction(next(words), WORD) < Fraction(law.probability_ct)
        return (0, 1) if first else (1, 0)
    if law.coin:
        word, chances = next(words), list(map(Fraction, law.probability_treated.values()))
        if len(chances) == 1:
            return (int(Fraction(word, WORD) < chances[0]),)
        reached = itertools.accumulate(chances)
        # Several arms are drawn by whole-number thresholds, in name order; past them is control.
        return (
            next((i for i, edge in enumerate(reached, 1) if word < math.floor(edge * WORD)), 0),
        )
    options = arrangements(law)
    usable = WORD - WORD % options  # words past the last whole multiple would favour low ranks
    return _arranged(law, next(word for word in words if word < usable) % options)


def arrangements(law: Law) -> int:
    """How many orders a cycle of a fixed count can have."""
    return _orders([*law.treated_periods.values(), law.controls])


def _orders(sizes: Sequence[int]) -> int:
    """The number of ways to lay out labels with these counts (a multinomial coefficient)."""
    return math.prod(math.comb(sum(sizes[: i + 1]), size) for i, size in enumerate(sizes))


def _arranged(law: Law, rank: int) -> tuple[int, ...]:
    """Arms in name order are the digits of the rank, the first the most significant."""
    sizes = [*law.treated_periods.values(), law.controls]
    codes, free = [0] * law.periods, list(range(law.periods))
    for code, size in enumerate(sizes[:-1], 1):
        digit, rank = divmod(rank, _orders(sizes[code:]))
        for slot in reversed(_subset(digit, len(free), size)):
            codes[free.pop(slot)] = code
    return tuple(codes)


def _subset(rank: int, size: int, members: int) -> list[int]:
    """The subset of range(size) with this many members at this rank in lexicographic order."""
    chosen = []
    for element in range(size):
        if len(chosen) == members:
            break
        holding = math.comb(size - element - 1, members - len(chosen) - 1)  # subsets that take it
        if rank < holding:
            chosen.append(element)
        else:
            rank -= holding
    return chosen
