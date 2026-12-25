"""Schedule admission, pair support, the assignment diagnostic and the seeded draw (§2.2, §8, §9)."""

import bisect
import hashlib
import itertools
import math
import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from numbers import Integral

from incr.switchback.numeric import SPLIT_FLOOR, split_p
from incr.switchback.types import Law, Panel, Procedure, refuse

PAIRED = ("independent_bernoulli_order", "shared_schedule")
ATTEMPTS = 100
WORD = 2**64
PROCEDURE = "increment.switchback.schedule.v1"
SEVERAL_ARMS = "increment.switchback.multi_arm_schedule.v1"
SEVERAL_ARMS_WINDOW = "increment.switchback.multi_arm_window.v1"


def draws(panel: Panel) -> list[Sequence[str]]:
    """The independent draws: one cycle of labels per block when shared, else per unit-cycle."""
    rows = panel.labels[:1] if panel.law.shared else panel.labels
    return [cycle for unit in rows for cycle in unit]


def unsupported_positions(panel: Panel, arm: str) -> list[int]:
    """Positions the pair holds in some draw where the arm or the control is always or never."""
    control = panel.law.control
    columns = list(zip(*draws(panel), strict=True))
    return [
        position
        for position, column in enumerate(columns)
        if any(label in (arm, control) for label in column)
        and any(column.count(label) in (0, len(column)) for label in (arm, control))
    ]


def windows(panel: Panel, arm: str) -> tuple[list[int], list[int]]:
    """Per unit, the number of windows labelled with the arm and with the control."""
    rows = [[cycle[0] for cycle in unit] for unit in panel.labels]
    return [row.count(arm) for row in rows], [row.count(panel.law.control) for row in rows]


def kept(panel: Panel, arm: str) -> list[bool]:
    """Per unit, whether it holds at least two windows of the arm and two of the control."""
    return [t >= 2 and c >= 2 for t, c in zip(*windows(panel, arm), strict=True)]


def counts(panel: Panel, arm: str, *, unobserved: bool = False) -> dict[str, object]:
    """The design counts one comparison's row reports (§11)."""
    law, units, cycles = panel.law, len(panel.units), panel.cycles
    out: dict[str, object] = {
        "n_units": units,
        "n_cycles": units * cycles,
        "n_blocks": cycles if law.shared else None,
    }
    if law.scheme in PAIRED:
        ct = sum(cycle[0] == law.control for cycle in draws(panel))
        out |= {"ct_cycles": ct, "tc_cycles": len(draws(panel)) - ct}
        out["probability_ct"] = law.probability_ct
    elif law.scheme == "fixed_count":
        m = law.treated_periods[arm]
        k = law.periods - sum(law.treated_periods.values()) + m
        out |= {"periods_per_cycle": k, "treated_periods": m, "treatment_probability": m / k}
    else:
        chance, several = law.probability_treated, len(law.treatments) > 1
        pair = chance[arm] + (1 - sum(chance.values()))
        out |= {"periods_per_cycle": 1, "treatment_probability": chance[arm]}
        if several:
            out["treatment_probability"] = chance[arm] / pair
        if not (unobserved and several):
            out |= _window_counts(panel, arm)
    return out


def _window_counts(panel: Panel, arm: str) -> dict[str, object]:
    law, units, cycles = panel.law, len(panel.units), panel.cycles
    treated, control = windows(panel, arm)
    keeps = kept(panel, arm)
    rows = range(1) if law.shared else range(units)
    n_kept = (units if keeps[0] else 0) if law.shared else sum(keeps)
    out: dict[str, object] = {
        "assigned_treated_windows": sum(treated[u] for u in rows),
        "assigned_control_windows": sum(control[u] for u in rows),
        "excluded_units": units - n_kept,
        "treated_windows": sum(treated[u] for u in rows if keeps[u]),
        "control_windows": sum(control[u] for u in rows if keeps[u]),
    }
    in_pair = out["treated_windows"] + out["control_windows"]
    if not n_kept:
        return out | {"n_units": 0, "n_cycles": 0, "n_blocks": None}
    if len(law.treatments) > 1:
        out["n_cycles"] = units * in_pair if law.shared else in_pair
        out["n_blocks"] = in_pair if law.shared else None
        return out | {"n_units": n_kept}
    return out | {"n_units": n_kept, "n_cycles": n_kept * cycles}


def _fault(panel: Panel) -> tuple[str, str, object, str, str] | None:
    """The first admission rule the realized schedule breaks: code, field, value, reason, route."""
    law, blocks = panel.law, draws(panel)
    if law.shared:
        for index, unit in enumerate(panel.labels):
            differs = [c for c in range(panel.cycles) if list(unit[c]) != list(blocks[c])]
            if differs:
                reason = "units of a shared schedule follow different orders in one block"
                route = "give every unit the block's order, or declare a per-unit law"
                return "schedule", "group", (panel.units[index], differs[0]), reason, route
    if law.scheme in PAIRED:
        ct = sum(cycle[0] == law.control for cycle in blocks)
        split = {"control_first": ct, "treatment_first": len(blocks) - ct}
        if split_p(ct, len(blocks), law.probability_ct) < SPLIT_FLOOR:
            reason = f"the realized orders contradict probability_ct={law.probability_ct}"
            route = "declare the probability the schedule was drawn with"
            return "implausible_split", "probability_ct", split, reason, route
        if law.shared and ct in (0, len(blocks)):
            reason = "every block has the same order, so blocks carry no treatment contrast"
            return "support", "cycles", split, reason, "use more blocks, or a probability near 0.5"
    elif len(law.treatments) == 1:
        (arm,) = law.treatments
        if law.scheme == "fixed_count" and unsupported_positions(panel, arm):
            reason = "a position is always or never treated across the draws"
            route = "use a schedule in which both arms occur at every position"
            return "support", "group", unsupported_positions(panel, arm), reason, route
        if law.scheme == "bernoulli_window" and not any(kept(panel, arm)):
            reason = "no unit has two treated and two control windows"
            route = "lengthen the experiment or use fewer, longer windows"
            return "support", "cycles", panel.cycles, reason, route
    return None


def admit(panel: Panel, procedures: Mapping[str, Procedure]) -> None:
    """Refuse a panel whose roster or realized schedule cannot carry the analysis (§2.2, §6)."""
    law = panel.law
    plain = [m.name for m in panel.measures if m.kind != "ratio" and m.forecast is None]
    enveloped = all(procedures[name].variance_bound is not None for name in plain)
    alone = len(panel.units) < 2 and not law.shared and law.scheme != "bernoulli_window"
    if alone and not enveloped:
        refuse(
            "units",
            field="unit",
            value=len(panel.units),
            reason="the interval of a per-unit schedule needs at least two units",
            route="analyse at least two units, or declare a variance envelope",
        )
    fault = _fault(panel)
    if fault is not None:
        code, field, value, reason, route = fault
        refuse(code, field=field, value=value, reason=reason, route=route)


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """What the admitted schedule realized, under today's field names (§9)."""

    randomization_law: str
    independence_grain: str
    n_units: int
    n_cycles: int
    washout_steps: int
    observation_steps: int
    burnout_steps: int
    carryover_order: int
    retained_steps: int
    washout_rows: int
    observation_rows: int
    burnout_rows: int
    retained_rows: int
    n_blocks: int | None = None
    probability_ct: float | None = None
    ct_cycles: int | None = None
    tc_cycles: int | None = None
    periods_per_cycle: int | None = None
    treated_periods: int | None = None
    treatment_probability: float | None = None
    per_arm_treated_periods: dict[str, int] | None = None
    per_arm_treatment_probability: dict[str, float] | None = None
    assigned_treated_windows: int | None = None
    assigned_control_windows: int | None = None
    treated_windows: int | None = None
    control_windows: int | None = None
    excluded_units: int | None = None
    events_before_start: int | None = None
    events_after_end: int | None = None
    schedule_complete: bool = True
    identifying_assumption: str = "no_residual_carryover_after_discarded_steps"
    integrity_failures: tuple[str, ...] = ()

    ct_count = property(lambda self: self.ct_cycles)
    tc_count = property(lambda self: self.tc_cycles)

    def as_dict(self) -> dict[str, object]:
        """Every field by name."""
        return asdict(self)


def diagnostic(panel: Panel) -> Diagnostic:
    """The diagnostic of an admitted panel; it reads no outcome."""
    law, units = panel.law, len(panel.units)
    periods = units * panel.cycles * law.periods
    retained = panel.observation_steps - panel.carryover_order
    several = len(law.treatments) > 1
    one = counts(panel, law.treatments[0])
    fields = {name: one.get(name) for name in ("probability_ct", "ct_cycles", "tc_cycles")}
    fields["periods_per_cycle"] = law.periods if law.scheme not in PAIRED else None
    if law.scheme == "fixed_count" and several:
        fields["per_arm_treated_periods"] = dict(law.treated_periods)
    elif law.scheme == "bernoulli_window" and several:
        fields["per_arm_treatment_probability"] = dict(law.probability_treated)
    elif law.scheme not in PAIRED:
        fields |= {k: v for k, v in one.items() if k.endswith(("_windows", "excluded_units"))}
        fields |= {k: one.get(k) for k in ("treated_periods", "treatment_probability")}
        units = one["n_units"] if not law.shared else units
    before, after = panel.events_outside or (None, None)
    return Diagnostic(
        randomization_law=law.scheme,
        independence_grain="shared_block" if law.shared else "unit_cycle",
        n_units=units,
        n_cycles=units * panel.cycles,
        n_blocks=panel.cycles if law.shared else None,
        washout_steps=panel.washout_steps,
        observation_steps=panel.observation_steps,
        burnout_steps=panel.burnout_steps,
        carryover_order=panel.carryover_order,
        retained_steps=retained,
        washout_rows=periods * panel.washout_steps,
        observation_rows=periods * panel.observation_steps,
        burnout_rows=periods * panel.burnout_steps,
        retained_rows=periods * retained,
        events_before_start=before,
        events_after_end=after,
        **fields,
    )


@dataclass(frozen=True, slots=True)
class Drawn:
    """A drawn schedule: the arm of every unit (in text order), cycle and period."""

    units: tuple[str, ...]
    labels: tuple[tuple[tuple[str, ...], ...], ...]
    procedure: str
    attempts: int


def _word(*, procedure: str, seed: int, law: Law, label: str, cycle: int, attempt: int) -> Iterator:
    """The 64-bit words of one cycle's draw, by counter: SHA-256 of the framed input (§8)."""
    head = procedure.encode() + b"\x00"
    for part in (str(seed), law.scheme, label):
        head += struct.pack(">I", len(part.encode())) + part.encode()
    for counter in itertools.count():
        frame = head + struct.pack(">QII", cycle, attempt, counter)
        yield int.from_bytes(hashlib.sha256(frame).digest()[:8], "big")


def _below(word: int, chance: float) -> bool:
    numerator, denominator = chance.as_integer_ratio()
    return word * denominator < numerator * WORD


def _uniform(words: Iterator, options: int) -> int:
    limit = WORD // options * options
    return next(word % options for word in words if word < limit)


def _subset(index: int, size: int, chosen: int) -> list[int]:
    """The index-th subset of range(size) with this many members, in lexicographic order."""
    members, element = [], 0
    while chosen:
        block = math.comb(size - element - 1, chosen - 1)
        if index < block:
            members.append(element)
            chosen -= 1
        else:
            index -= block
        element += 1
    return members


def _arrangements(sizes: Sequence[int]) -> int:
    return math.prod(math.comb(sum(sizes[: i + 1]), size) for i, size in enumerate(sizes))


def _cycle(law: Law, words: Iterator) -> tuple[str, ...]:
    """One cycle's labels from its word stream."""
    control, arms = law.control, law.treatments
    if law.scheme in PAIRED:
        first = _below(next(words), law.probability_ct)
        return (control, arms[0]) if first else (arms[0], control)
    if law.scheme == "bernoulli_window":
        word, total, edges = next(words), Fraction(0), []
        if len(arms) == 1:
            return (arms[0] if _below(word, law.probability_treated[arms[0]]) else control,)
        for arm in arms:
            total += Fraction(law.probability_treated[arm])
            edges.append(math.floor(total * WORD))
        return ((*arms, control)[bisect.bisect_right(edges, word)],)
    sizes = [law.treated_periods[arm] for arm in arms]
    sizes.append(law.periods - sum(sizes))
    index = _uniform(words, _arrangements(sizes))
    labels, free = [control] * law.periods, list(range(law.periods))
    for position, arm in enumerate(arms):
        later = _arrangements(sizes[position + 1 :])
        taken = [free[slot] for slot in _subset(index // later, len(free), sizes[position])]
        index %= later
        for slot in taken:
            labels[slot] = arm
        free = [slot for slot in free if slot not in taken]
    return tuple(labels)


def _check_draw(law: Law, units: object, cycles: object, seed: object) -> tuple[str, ...]:
    text = isinstance(units, Sequence) and not isinstance(units, str | bytes)
    if not text or not units or any(not isinstance(u, str) or not u for u in units):
        route = "pass units as distinct non-empty text labels"
        refuse("observation_schedule", field="units", value=units, reason=route, route=route)
    if len(set(units)) != len(units):
        route = "name each unit once"
        refuse("observation_schedule", field="units", value=units, reason=route, route=route)
    if isinstance(cycles, bool) or not isinstance(cycles, Integral) or cycles < 1:
        route = "pass cycles as a positive whole number"
        refuse("observation_schedule", field="cycles", value=cycles, reason=route, route=route)
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**63:
        route = "pass seed as a whole number from 0 to 2**63 - 1"
        refuse("observation_schedule", field="seed", value=seed, reason=route, route=route)
    if law.scheme == "fixed_count":
        sizes = [*law.treated_periods.values(), law.periods - sum(law.treated_periods.values())]
        if _arrangements(sizes) > WORD:
            refuse(
                "draw_space",
                field="periods_per_cycle",
                value=law.periods,
                reason="a cycle has more possible orders than one draw can address",
                route="use fewer periods per cycle or fewer arms",
            )
    return tuple(sorted(units))


def draw(law: Law, units: Sequence[str], cycles: int, seed: int) -> Drawn:
    """Draw every unit, cycle and period from the seed, redrawing unsupported schedules (§8)."""
    roster = _check_draw(law, units, cycles, seed)
    several = len(law.treatments) > 1
    procedure = SEVERAL_ARMS_WINDOW if law.scheme == "bernoulli_window" else SEVERAL_ARMS
    procedure = procedure if several else PROCEDURE
    stream = {"procedure": procedure, "seed": int(seed), "law": law}
    for attempt in range(ATTEMPTS):
        blocks = {
            (label, cycle): _cycle(law, _word(**stream, label=label, cycle=cycle, attempt=attempt))
            for label in ([""] if law.shared else roster)
            for cycle in range(cycles)
        }
        labels = tuple(
            tuple(blocks["" if law.shared else unit, cycle] for cycle in range(cycles))
            for unit in roster
        )
        panel = Panel(law, roster, int(cycles), labels, (), 0, 1, 0, 0)
        if _fault(panel) is None and not (several and _pair_unsupported(panel)):
            return Drawn(roster, labels, procedure, attempt + 1)
    refuse(
        "support",
        field="seed",
        value=seed,
        reason=f"no schedule in {ATTEMPTS} attempts gave every arm support against control",
        route="add cycles or units",
    )


def _pair_unsupported(panel: Panel) -> bool:
    """Whether some control-treatment pair of a several-arm draw lacks support."""
    if panel.law.scheme == "bernoulli_window":
        return any(not any(kept(panel, arm)) for arm in panel.law.treatments)
    return any(unsupported_positions(panel, arm) for arm in panel.law.treatments)
