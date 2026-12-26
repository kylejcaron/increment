"""Experiments that ran on the same units: do their effects add up, or does one change the other?

Units that are in every experiment fall into groups by their arms, and each answer is a weighted sum
of the groups' averages. Section numbers are those of pilot/features/overlap/method.md.
"""

import math
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache, reduce
from itertools import permutations, product
from operator import add
from typing import NamedTuple, Protocol

import narwhals as nw
import numpy as np
from narwhals.dependencies import is_ibis_table
from scipy import special

from incr.cells import DECISION_REASONS, Arms, Decision, Key, Needs, Note, Slice
from incr.cells import Row as Judged
from incr.columns import open_table
from incr.design import Randomized, label
from incr.errors import OutOfRange, check_choice, check_count, check_text, refuse
from incr.metrics import Metric, written
from incr.moments import Moments
from incr.numerics import critical, down, p_value
from incr.plan import decide
from incr.reading import read, summary_of
from incr.sample_ratio import SampleRatio, check_arms
from incr.spec import Spec
from incr.tables import aligned, as_frame, as_text

GROUP = "(group)"  # the column of each unit's combination of arms
MOST = 5  # experiments compared at once: with six, 64 groups
# Nothing is concluded from a group with fewer units, or with fewer conversions or misses.
FEW, SPARSE = 30, 10
INTERACTION, BOTH = "interaction", "both"
REASONS = {
    "no_units": "no unit is in one of the groups",
    "no_values": "no unit of one of the groups has a value",
    "same_layer": "the experiments share a layer, so no unit is in both",
    "too_few_units": "a group has one unit, which has no spread",
    "zero_variance": "the values of a group are all the same, so there is no error",
    "not_tested": "it is not in compare=, so it has no interval and nothing is concluded",
    "not_representable": "it is too large a number to hold",
    "small_group": f"a group has fewer than {FEW} units: read the interval as rough",
    "few_conversions": f"a group has fewer than {SPARSE} conversions or misses: read the interval as rough",
    # Of a lift alone.
    "nonpositive_mean": "the average it is relative to is zero or below",
    "unreliable_lift": "the average it is relative to is too close to zero for its noise",
}
_NO_KEYS: Mapping[str, str] = {}
KEYS = ("metric", "experiment", "other", "comparison")
NO_EFFECT = ("no_units", "no_values", "same_layer")
NO_ERROR = (*NO_EFFECT, "too_few_units", "zero_variance")
DELIVERED = "delivered_other_arm"
VERDICT_REASONS = DECISION_REASONS | {DELIVERED: "units got another arm than the one assigned"}


class Assigned(Protocol):
    """What `incr.assignment.compile` gives."""

    targets: Mapping[str, object]

    def assign_all(self, target: str, units: Iterable[str]) -> list:
        """What each unit gets on a target."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Row:
    """One comparison of one metric. `effect` is `on` less `off`, in the metric's own units."""

    metric: str
    experiment: str | None = None  # in a scan: the one whose effect is compared,
    other: str | None = None  # and the one that may change it
    comparison: str
    off: float | None = None  # the average without what is compared, and with it; of an interaction
    on: float | None = None  # the first experiment's effect with the last one off, and on
    effect: float | None = None
    effect_lower: float | None = None
    effect_upper: float | None = None
    scale: str = "diff"
    confidence: float | None = None
    p_value: float | None = None
    finding: str
    reason: str | None = None  # a word of REASONS
    p_adjusted: float | None = None  # by the number of tests; compare it with `alpha`
    se: float | None = None
    df: float | None = None
    n: int = 0  # units with a value, in all groups compared
    n_smallest: int = 0  # and in the smallest of them
    lift: float | None = None  # `effect` over `off`; of an interaction, one lift less the other
    lift_lower: float | None = None
    lift_upper: float | None = None
    lift_reason: str | None = None
    role: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupRow:
    """One metric in one combination of arms."""

    metric: str
    group: str
    units: int  # in the group
    n: int  # with a value
    mean: float | None
    sd: float | None
    successes: int | None  # of a conversion


@dataclass(frozen=True, slots=True, kw_only=True)
class DeliveredRow:
    """What the units of one group got of one experiment."""

    group: str
    experiment: str
    as_assigned: int
    other_arm: int
    nothing: int


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Overlap:
    """The comparisons, the groups behind them, and whether all experiments can launch together."""

    rows: tuple[Row, ...]
    groups: tuple[GroupRow, ...]
    delivered: tuple[DeliveredRow, ...] = ()  # empty when `delivered` names no column
    decision: Decision  # about launching both; its reasons are words of VERDICT_REASONS
    sample_ratio: SampleRatio | None  # the groups' sizes beside the planned shares; None: a scan
    left_out: int  # units that are not in enough of the experiments
    notes: tuple[Note, ...] = ()
    backend: str | None = None

    def to_frame(
        self, of: str = "rows", detail: str = "default", backend: str | None = None
    ) -> object:
        """The `rows`, the `groups` or what was `delivered` as a dataframe.

        It is of the data's own library unless `backend` names another; `detail="full"` has every
        column of the rows.
        """
        check_choice("of", of, ("rows", "groups", "delivered"))
        check_choice("detail", detail, ("default", "full"))
        kind = {"rows": Row, "groups": GroupRow, "delivered": DeliveredRow}[of]
        names = list(kind.__dataclass_fields__) if of != "rows" else self._names(detail)
        return as_frame(getattr(self, of), names, backend or self.backend)

    def row(self, **keys: object) -> Row:
        """The one row with these keys, such as `metric="orders", comparison="interaction"`."""
        found = self.rows
        for name, value in keys.items():
            check_choice("a key of a row", name, KEYS)
            have = tuple(dict.fromkeys(getattr(row, name) for row in found))
            check_choice(name, value, have)
            found = [row for row in found if getattr(row, name) == value]
        if len(found) > 1:
            left = [name for name in KEYS if len({getattr(row, name) for row in found}) > 1]
            route = f"result.row(..., {left[0]}=<one of its values in result.rows>)"
            reason = f"{len(found)} rows have the keys given"
            refuse("missing_option", field=left[0], value=None, route=route, reason=reason)
        return found[0]

    def _names(self, detail: str = "default") -> list[str]:
        """Twelve columns, or all of them; a scan's two further keys move two to full detail."""
        names = list(Row.__dataclass_fields__)
        scanned = any(row.experiment for row in self.rows)
        if detail == "default":
            names = names[: names.index("reason") + 1]
            names = [name for name in names if not scanned or name not in ("on", "p_value")]
        return [name for name in names if scanned or name not in ("experiment", "other")]

    def __repr__(self) -> str:
        """The rows, what an interaction not shown may still be, and what else a reader must know."""
        lines = aligned(as_text(self.rows, self._names()))
        lines += _not_shown(self.rows)
        if any(row.role in ("primary", "guardrail") for row in self.rows):
            because = f" ({', '.join(self.decision.reasons)})" if self.decision.reasons else ""
            lines.append(f"launching both: {self.decision.verdict}{because}")
        if self.sample_ratio is not None and self.sample_ratio.finding != "unavailable":
            lines.append(f"group sizes: {self.sample_ratio.finding}")
        if self.left_out:
            lines.append(
                f"{self.left_out:,} units are in too few of the experiments and are left out"
            )
        lines += [f"note: {note.metric}: {note.message}" for note in self.notes]
        said = dict.fromkeys(row.reason for row in self.rows if row.reason)
        return "\n".join([*lines, *(f"{reason}: {REASONS[reason]}" for reason in said)])


def _not_shown(rows: Iterable[Row]) -> list[str]:
    """How large the interactions that were not shown may still be, by metric."""
    hidden: dict[str, dict[frozenset, Row]] = {}
    for row in rows:
        if row.comparison == INTERACTION and row.finding == "inconclusive":
            hidden.setdefault(row.metric, {})[frozenset((row.experiment, row.other))] = row
    lines = []
    for metric, by_pair in hidden.items():
        ends = [(row.effect_lower, row.effect_upper) for row in by_pair.values()]
        if len(ends) == 1:
            said, fits = "no interaction is shown", "one from {:.4g} to {:.4g}".format(*ends[0])
        else:
            said = f"{len(ends)} interactions are not shown"
            fits = f"one as large as {max(max(-lower, upper) for lower, upper in ends):.4g}"
        lines.append(
            f"{metric}: {said}, which is no proof of none: {fits} per unit fits these data"
        )
    return lines


# The questions


def analyze(
    data: object,
    *,
    arms: Sequence[str],
    controls: Sequence[object],
    metrics: Iterable[Metric],
    compare: Collection[str] | Mapping[str, Collection[str]] | None = None,
    allocations: Sequence[Mapping[object, float]] | None = None,
    assignment: Assigned | None = None,
    delivered: Sequence[str | None] | None = None,
    unit: str | None = None,
    alpha: float = 0.05,
) -> Overlap:
    """Whether the effects of two to five experiments on the same units add up.

    `data` has a row per unit and, in `arms`, a column per experiment: the unit's arm, null when it
    is not in that experiment. `controls` names each experiment's control. Use only units whose
    entry to every experiment was settled before any of them could act. Units must be independent,
    and drawn independently in each experiment, at the shares in `allocations`, if you know them.
    With `assignment`, a compiled configuration, `arms` are its experiments and each unit's arms
    are worked out from `unit`. The table may lie in a warehouse.

    `compare` names the comparisons to test, for all metrics or by metric. They share `alpha`, so
    choose them before you look. Left out, it is the interaction, and launching both for a primary
    or a guardrail; with three experiments or more, everything, about the first one's effect.
    `delivered` has a column per experiment with the arm the unit really got.
    """
    names, sides, frame = _sides(data, arms, controls, allocations, assignment, unit, most=MOST)
    spec = _declared(metrics, alpha, unit, names)
    shares = None if any(side.shares is None for side in sides) else [side.shares for side in sides]
    contrasts = _contrasts(names, shares)
    tested = _tested(spec.metrics, contrasts, compare)
    layer = _shared_layer(sides)
    if layer is not None:
        route, reason = "arms=<experiments that are not in one layer>", REASONS["same_layer"]
        refuse("unsupported", field="arms", value=layer, route=route, reason=reason)
    places = [_bits(place, len(sides)) for place in range(2 ** len(sides))]
    if shares is not None:
        planned = {_group_name(names, bits): float(_chance(shares, bits)) for bits in places}
        spec = spec.replace(design=Randomized(allocation=planned, scheme="independent"))
    frame, left_out = _joined(frame, sides, least=len(sides))
    held = _Held.of(frame, spec, names)
    test = _Test.of(alpha, sum(map(len, tested.values())))
    rows, groups = [], []
    for metric in spec.metrics:
        found = [held.group(metric, dict(enumerate(bits))) for bits in places]
        groups += [
            _shown(metric, _group_name(names, bits), one)
            for bits, one in zip(places, found, strict=True)
        ]
        rows += _rows(metric, contrasts, found, test, tested[metric.name])
    got = _delivered(frame, sides, delivered)
    sizes = check_arms(held.arms)
    decision = _decision(spec, rows, sizes)
    if any(row.other_arm for row in got):
        decision = Decision("not_evaluated", tuple(sorted({*decision.reasons, DELIVERED})))
    return Overlap(
        rows=tuple(rows),
        groups=tuple(groups),
        delivered=got,
        decision=decision,
        sample_ratio=sizes,
        left_out=left_out,
        notes=held.notes,
        backend=held.backend,
    )


def scan(
    data: object,
    *,
    arms: Sequence[str],
    controls: Sequence[object],
    metrics: Iterable[Metric],
    experiment: str | None = None,
    assignment: Assigned | None = None,
    unit: str | None = None,
    alpha: float = 0.05,
) -> Overlap:
    """Which of many experiments change each other's effect: every pair, on the units in both.

    The table is that of `analyze`. Each experiment's effect is compared with each other one off and
    on, and all these tests share `alpha`; with `experiment`, only what changes that one's effect is
    looked at. Name every experiment you would have looked at, also one with few units.
    """
    names, sides, frame = _sides(data, arms, controls, None, assignment, unit)
    spec = _declared(metrics, alpha, unit, names, scanned=True)
    if experiment is not None:
        check_choice("experiment", experiment, names)
    frame, left_out = _joined(frame, sides, least=2)
    held = _Held.of(frame, spec, names)
    pairs = [
        (one, other)
        for one, other in permutations(range(len(names)), 2)
        if experiment in (None, names[one])
    ]
    contrasts = _pair_contrasts()
    asked, places = (
        [contrast.name for contrast in contrasts],
        [_bits(place, 2) for place in range(4)],
    )
    test = _Test.of(alpha, len(contrasts) * len(pairs) * len(spec.metrics))
    rows, groups = [], []
    for metric in spec.metrics:
        known: dict[tuple[int, int], list[Group]] = {}
        for one, other in pairs:
            keys = {"experiment": names[one], "other": names[other]}
            if _shared_layer([sides[one], sides[other]]) is not None:
                rows += [_empty(metric, name, "same_layer", keys) for name in asked]
                continue
            if (other, one) in known:  # the same groups, named the other way round
                neither, first, second, both = known[other, one]
                found = [neither, second, first, both]
            else:
                found = [held.group(metric, {one: a, other: b}) for a, b in places]
                known[one, other] = found
                pair = names[one], names[other]
                groups += [
                    _shown(metric, _group_name(pair, bits), group)
                    for bits, group in zip(places, found, strict=True)
                ]
            rows += _rows(metric, contrasts, found, test, asked, keys)
    return Overlap(
        rows=tuple(rows),
        groups=tuple(groups),
        decision=Decision("not_evaluated", ("incomplete_scope",)),
        sample_ratio=None,
        left_out=left_out,
        notes=held.notes,
        backend=held.backend,
    )


# Planning (§7)


@dataclass(frozen=True, slots=True, kw_only=True)
class Chance:
    """How often runs of the planned size conclude something about one comparison."""

    metric: str
    comparison: str
    true_effect: float  # in the outcomes imagined
    chance: float  # the share of all runs that find it
    chance_lower: float  # what the number of runs leaves uncertain, at 95%
    chance_upper: float
    chance_of: str  # "power", or "false_alarm" when there is nothing of that kind to find
    ready: float  # the share of runs with enough units in every group to conclude anything


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Simulation:
    """What to expect of a run of this size, if the outcomes are as imagined."""

    rows: tuple[Chance, ...]
    launches: float | None  # the share of runs that pass launching both; None: no primary tests it
    expected: Mapping[str, float]  # group -> units
    units: int
    runs: int
    seed: int
    backend: str | None = None

    def to_frame(self, backend: str | None = None) -> object:
        """The rows as a dataframe, in the data's own library unless `backend` names another."""
        return as_frame(self.rows, list(Chance.__dataclass_fields__), backend or self.backend)

    def __repr__(self) -> str:
        lines = aligned(as_text(self.rows, list(Chance.__dataclass_fields__)))
        sizes = ", ".join(f"{group}: {size:,.0f}" for group, size in self.expected.items())
        lines.append(f"units expected: {sizes}")
        if self.launches is not None:
            lines.append(f"launching both passes in {self.launches:.1%} of runs")
        return "\n".join(lines)


def simulate(
    data: object,
    *,
    units: int,
    allocations: Sequence[Mapping[object, float]],
    arms: Sequence[str],
    controls: Sequence[object],
    metrics: Iterable[Metric],
    seed: int,
    compare: Collection[str] | Mapping[str, Collection[str]] | None = None,
    alpha: float = 0.05,
    runs: int = 2000,
) -> Simulation:
    """How often an experiment with this many units in all experiments would find each comparison.

    `data` is a table as `analyze` takes it, of imagined units: every combination of arms has rows,
    each row an equally likely unit of that group. A run draws the group sizes from the planned
    shares and the units of each group from its rows, and is analyzed as `analyze` would.
    """
    units, runs = check_count("units", units), check_count("runs", runs)
    seed = check_count("seed", seed, least=0)
    names, sides, frame = _sides(data, arms, controls, allocations, None, None, most=MOST)
    spec = _declared(metrics, alpha, None, names)
    shares = [side.shares for side in sides]
    if None in shares:
        route = "allocations=[{'<arm>': <share>, ...}, ...]"
        refuse("missing_option", field="allocations", value=None, route=route)
    contrasts = _contrasts(names, shares)
    tested = _tested(spec.metrics, contrasts, compare)
    places = [_bits(place, len(sides)) for place in range(2 ** len(sides))]
    frame, _ = _joined(frame, sides, least=len(sides))
    imagined, backend = _imagined(frame, spec, [_group_name(names, bits) for bits in places])
    chances = [_chance(shares, bits) for bits in places]
    asked = [
        (at, metric, contrast)
        for at, metric in enumerate(spec.metrics)
        for contrast in contrasts
        if contrast.name in tested[metric.name]
    ]
    test = _Test.of(alpha, len(asked))
    found, ready, launched = [0] * len(asked), [0] * len(asked), 0
    rng, order = np.random.Generator(np.random.PCG64(seed)), _drawing_order(chances)
    for _ in range(runs):
        sizes = _sizes(rng, units, order)
        drawn = [one.draw(rng, size) for one, size in zip(imagined, sizes, strict=True)]
        rows = [
            _row(metric, contrast, [one[at] for one in drawn], test)
            for at, metric, contrast in asked
        ]
        for place, (row, (_, metric, contrast)) in enumerate(zip(rows, asked, strict=True)):
            ready[place] += row.effect_lower is not None and row.reason is None
            found[place] += row.finding in _sought(metric, contrast)
        launched += _decision(spec, rows, SampleRatio({}, None, "consistent")).verdict == "pass"
    whole = [one.held(one.rows) for one in imagined]
    decides = any(BOTH in tested[one.name] for one in spec.metrics if one.role == "primary")
    return Simulation(
        rows=tuple(
            _chance_row(metric, contrast, [one[at] for one in whole], hits, enough / runs, runs)
            for (at, metric, contrast), hits, enough in zip(asked, found, ready, strict=True)
        ),
        launches=launched / runs if decides else None,
        expected={
            _group_name(names, bits): float(units * chance)
            for bits, chance in zip(places, chances, strict=True)
        },
        units=units,
        runs=runs,
        seed=seed,
        backend=backend,
    )


class _Imagined(NamedTuple):
    """The different units of one group, and how many rows of the table each has."""

    values: np.ndarray  # a row per different unit, a column per metric
    rows: np.ndarray
    metrics: tuple[Metric, ...]

    def draw(self, rng: np.random.Generator, size: int) -> list["Group"]:
        """What a run of `size` units of the group holds, by metric (§7 step 5)."""
        if len(self.rows) == 1 or not size:
            many = np.zeros(len(self.rows), dtype=np.int64)
            many[0] = size
        else:
            many = rng.multinomial(size, self.rows / self.rows.sum())
        return self.held(many)

    def held(self, many: np.ndarray) -> list["Group"]:
        """The group, by metric, in which each unit occurs so many times."""
        return [
            _of_values(metric, column, many)
            for metric, column in zip(self.metrics, self.values.T, strict=True)
        ]


def _of_values(metric: Metric, column: np.ndarray, many: np.ndarray) -> "Group":
    n = int(many.sum())
    if not n:
        return Group(0, 0)
    held = many > 0
    column, many = column[held], many[held]
    base = float(column.min())
    away = column - base
    rest = float(many @ away) / n
    about = float(many @ (away - rest) ** 2) if len(column) > 1 else 0.0
    ones = round(float(many @ column)) if metric.kind == "conversion" else None
    return Group(n, n, base, rest, about, ones)


def _imagined(
    frame: nw.DataFrame, spec: Spec, groups: Sequence[str]
) -> tuple[list[_Imagined], str | None]:
    """The outcomes of every group, all metrics of a unit kept together."""
    needs = {metric.name: Needs(moments=False, values=True) for metric in spec.metrics}
    here = set(_collected(frame.select(GROUP).unique())[GROUP].to_list())
    lacking = [name for name in groups if name not in here]
    if lacking:
        route = "data=<the table with rows for every combination of arms>"
        refuse("too_few_arms", field="data", value=lacking[0], route=route)
    reading = read(frame.to_native(), spec.replace(control=groups[0]), needs)
    columns = [reading.values(metric, None)[metric.outcome] for metric in spec.metrics]
    values = np.column_stack(columns) + 0.0  # -0.0 is 0.0
    if np.isnan(values).any():
        route, reason = "missing='zero' or the table without those rows", "a unit has no outcome"
        refuse("missing_values", field="metrics", value="skip", route=route, reason=reason)
    found = []
    for name in groups:
        different, many = np.unique(values[reading.units.arm == name], axis=0, return_counts=True)
        found.append(_Imagined(different, many, spec.metrics))
    return found, reading.backend


def _drawing_order(chances: Sequence[Fraction]) -> list[tuple[int, float]]:
    """The groups, the least likely first, each with its chance among those left (§7 step 4)."""
    left, order = Fraction(1), []
    for chance, place in sorted(zip(chances, range(len(chances)), strict=True)):
        order.append((place, float(chance / left)))
        left -= chance
    return order


def _sizes(rng: np.random.Generator, units: int, order: Sequence[tuple[int, float]]) -> list[int]:
    sizes = [0] * len(order)
    for place, chance in order[:-1]:
        sizes[place] = int(rng.binomial(units, chance))
        units -= sizes[place]
    sizes[order[-1][0]] = units
    return sizes


def _sought(metric: Metric, contrast: "Contrast") -> tuple[str, ...]:
    """The findings a run is hoped to give (§7 step 6)."""
    if metric.margin_diff is not None:
        return ("no_worse",)
    if metric.better is not None and contrast.averages:
        return ("better",)
    return "better", "worse", "higher", "lower"


def _chance_row(
    metric: Metric,
    contrast: "Contrast",
    groups: Sequence["Group"],
    hits: int,
    ready: float,
    runs: int,
) -> Chance:
    """`groups` are the outcomes imagined, whose comparison is the truth."""
    truth = _row(metric, contrast, groups, None).effect
    spread = max(math.sqrt(one.about / one.n) + abs(one.base + one.rest) / 1e3 for one in groups)
    truth = 0.0 if abs(truth) <= 1e-12 * spread else truth  # what decimals leave of nothing
    good = 1.0 if metric.better == "higher" else -1.0
    several = len(_sought(metric, contrast)) > 1
    there = truth != 0.0 if several else good * (truth - _null(metric)) > 0.0
    return Chance(
        metric=metric.name,
        comparison=contrast.name,
        true_effect=truth,
        chance=hits / runs,
        chance_lower=float(special.betaincinv(hits, runs - hits + 1, 0.025)) if hits else 0.0,
        chance_upper=float(special.betainccinv(hits + 1, runs - hits, 0.025))
        if hits < runs
        else 1.0,
        chance_of="power" if there else "false_alarm",
        ready=ready,
    )


# The comparisons (§2)


class Contrast(NamedTuple):
    """A comparison, as weights on the groups' averages: what `on` adds up to less what `off` does."""

    name: str
    off: tuple[float, ...]
    on: tuple[float, ...]

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(on - off for off, on in zip(self.off, self.on, strict=True))

    @property
    def averages(self) -> bool:
        """Whether both sides are averages of units, as an interaction's are not."""
        return min(*self.off, *self.on) >= 0.0


def _bits(place: int, count: int) -> tuple[int, ...]:
    """The arms of a group by its place, 1 for on: the first experiment changes fastest."""
    return tuple(place >> at & 1 for at in range(count))


def _signed(name: str, count: int, fixed: Mapping[int, int]) -> Contrast:
    """The effect of the experiments not fixed on each other's effect; of one alone, its effect."""
    free = [at for at in range(count) if at not in fixed]
    off, on = [], []
    for bits in (_bits(place, count) for place in range(2**count)):
        weight = 0.0
        if all(bits[at] == bit for at, bit in fixed.items()):
            weight = float(math.prod(1 if bits[at] else -1 for at in free))
        last = bits[free[-1]]  # the two sides: with the last free experiment on, and off
        on.append(weight if last else 0.0)
        off.append(0.0 if last else 0.0 - weight)
    return Contrast(name, tuple(off), tuple(on))


def _contrasts(
    names: Sequence[str], shares: Sequence[tuple[Fraction, Fraction]] | None
) -> list[Contrast]:
    """Everything two experiments are asked, or three to five about the first of them."""
    count, found = len(names), []
    word = ("off", "on")
    for at in range(count) if count == 2 else [0]:
        others = [one for one in range(count) if one != at]
        for setting in product((0, 1), repeat=len(others)):
            fixed = dict(zip(others, setting, strict=True))
            given = ", ".join(f"{names[one]} {word[bit]}" for one, bit in fixed.items())
            found.append(_signed(f"{names[at]} with {given}", count, fixed))
        if count == 2 and shares is not None:
            other = others[0]
            weigh = [
                (bits, float(shares[other][bits[other]]))
                for bits in (_bits(p, 2) for p in range(4))
            ]
            off = tuple(0.0 if bits[at] else share for bits, share in weigh)
            on = tuple(share if bits[at] else 0.0 for bits, share in weigh)
            found.append(Contrast(f"{names[at]} with {names[other]} as planned", off, on))
    if count == 2:
        found.append(Contrast(BOTH, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))
    else:
        last = count - 1
        for bit in (0, 1):
            name = f"{INTERACTION} with {names[last]} {word[bit]}"
            found.append(_signed(name, count, {last: bit}))
    return [*found, _signed(INTERACTION, count, {})]


def _pair_contrasts() -> list[Contrast]:
    """What a scan asks of each pair."""
    found = [_signed(f"other {word}", 2, {1: bit}) for bit, word in enumerate(("off", "on"))]
    return [*found, _signed(INTERACTION, 2, {})]


def _tested(
    metrics: Sequence[Metric], contrasts: Sequence[Contrast], compare: object
) -> dict[str, list[str]]:
    """The comparisons that are tested, by metric."""
    known = [one.name for one in contrasts]
    if compare is None:
        if BOTH not in known:
            return {metric.name: known for metric in metrics}
        by_role = {"guardrail": [BOTH], "primary": [BOTH, INTERACTION]}
        return {metric.name: by_role.get(metric.role, [INTERACTION]) for metric in metrics}
    named = {metric.name for metric in metrics}
    given = compare if isinstance(compare, Mapping) else dict.fromkeys(named, compare)
    route = f"compare=[{INTERACTION!r}]"
    for name, asked in given.items():
        if name not in named:
            refuse(
                "unknown_metric", field="compare", value=name, allowed=sorted(named), route=route
            )
        if isinstance(asked, str) or not isinstance(asked, Collection):
            refuse("invalid_option", field="compare", value=asked, allowed=known, route=route)
        for one in asked:
            if isinstance(one, str) and one.endswith(" as planned") and one not in known:
                way = "allocations=[{'<arm>': <share>, ...}, ...]"
                refuse("missing_option", field="allocations", value=None, route=way)
            check_choice("compare", one, known)
    if not any(given.values()):
        refuse("invalid_option", field="compare", value=compare, allowed=known, route=route)
    return {
        metric.name: [n for n in known if n in given.get(metric.name, ())] for metric in metrics
    }


# From groups to rows (§3, §4)


class Group(NamedTuple):
    """One metric in one combination of arms. The average is `base + rest`: kept apart, a large
    offset takes no digits from a difference (§9).
    """

    units: int
    n: int
    base: float = 0.0
    rest: float = 0.0
    about: float = 0.0  # sum of squares about the average
    successes: int | None = None

    @property
    def variance(self) -> float:
        """Of the average."""
        return self.about / (self.n - 1) / self.n


def _pooled(units: int, parts: Iterable[Moments | None]) -> Group:
    """Groups of units taken together."""
    parts = [one for one in parts if one is not None and one.n]
    if not parts:
        return Group(units, 0)
    n, base = sum(one.n for one in parts), min(one.ref[0] for one in parts)
    away = [(one, one.ref[0] - base) for one in parts]
    rest = math.fsum(x for one, d in away for x in (one.n * d, one.c1[0])) / n
    terms = ((one.c2[0][0], 2.0 * d * one.c1[0], one.n * d * d) for one, d in away)
    square = math.fsum(x for three in terms for x in three)
    about = square - n * rest * rest  # exactly 0 when all values are the same: so are residuals
    ones = [one.successes for one in parts]
    return Group(units, n, base, rest, about, None if None in ones else sum(ones))


class _Test(NamedTuple):
    """What each of the comparisons that share `alpha` is tested at."""

    count: int
    level: float  # rounded down; 0.0 when no float is small enough
    confidence: float

    @classmethod
    def of(cls, alpha: float, count: int) -> "_Test":
        return cls(count, down(Fraction(alpha) / max(count, 1)), 1.0 - alpha / max(count, 1))


def _null(metric: Metric) -> float:
    """What the metric is tested against: the loss it tolerates, with its sign."""
    if metric.margin_diff is None:
        return 0.0
    return -metric.margin_diff if metric.better == "higher" else metric.margin_diff


def _rows(
    metric: Metric,
    contrasts: Sequence[Contrast],
    groups: Sequence[Group],
    test: _Test,
    tested: Collection[str],
    keys: Mapping[str, str] = _NO_KEYS,
) -> list[Row]:
    """A metric's rows; the two effects of the first experiment come before their interaction."""
    rows = []
    for contrast in contrasts:
        row = _row(metric, contrast, groups, test if contrast.name in tested else None, keys)
        if contrast.averages:
            row = _with_lift(row, contrast, groups, test)
        elif len(groups) == 4:
            row = _with_lift_change(row, rows[0], rows[1])
        rows.append(row)
    return rows


def _empty(metric: Metric, name: str, reason: str, keys: Mapping[str, str], **known: int) -> Row:
    return Row(
        metric=metric.name,
        comparison=name,
        finding="unavailable",
        reason=reason,
        lift_reason=reason,
        role=metric.role,
        **keys,
        **known,
    )


def _row(
    metric: Metric,
    contrast: Contrast,
    groups: Sequence[Group],
    test: _Test | None,
    keys: Mapping[str, str] = _NO_KEYS,
) -> Row:
    """One comparison on the metric's own scale; `test` is None when it is not tested."""
    used = [(w, one) for w, one in zip(contrast.weights, groups, strict=True) if w]
    sizes = [one.n for _, one in used]
    reason = _shortfall([one for _, one in used], tested=test is not None)
    row = _empty(metric, contrast.name, reason, keys, n=sum(sizes), n_smallest=min(sizes))
    if reason in NO_EFFECT:
        return row
    centre = min(one.base for _, one in used)
    off, on, effect = (
        math.fsum(
            x for w, one in _with(side, groups) for x in (w * (one.base - centre), w * one.rest)
        )
        for side in (contrast.off, contrast.on, contrast.weights)
    )
    offset = centre if contrast.averages else 0.0
    row = replace(row, off=off + offset, on=on + offset, effect=effect, lift_reason=None)
    if reason in NO_ERROR:
        return row
    parts = [(w * w * one.variance, one.n - 1) for w, one in used]
    total = math.fsum(part for part, _ in parts)
    if not total:  # a spread whose square is below the floats
        return replace(row, reason="zero_variance")
    se = math.sqrt(total)
    df = 1.0 / math.fsum((part / total) ** 2 / free for part, free in parts)
    row = replace(row, se=se, df=df)
    if test is None:
        return replace(row, finding="not_tested")
    half = _critical(test, df) * se
    lower, upper = effect - half, effect + half
    if not (math.isfinite(lower) and math.isfinite(upper)):
        return replace(row, reason="not_representable")
    p = p_value((effect - _null(metric)) / se, df, "two-sided")
    good = metric.better if contrast.averages else None
    finding = "inconclusive" if reason else _finding(_null(metric), good, lower, upper)
    return replace(
        row,
        effect_lower=lower,
        effect_upper=upper,
        confidence=test.confidence,
        p_value=p,
        p_adjusted=min(1.0, test.count * p),
        finding=finding,
    )


def _with(weights: Sequence[float], groups: Sequence[Group]) -> Iterable[tuple[float, Group]]:
    return ((w, one) for w, one in zip(weights, groups, strict=True) if w)


def _critical(test: _Test, df: float) -> float:
    """The Student-t value of an interval's ends, infinite when no float holds it."""
    try:
        return critical(test.level / 2.0, df)
    except OutOfRange:
        return math.inf


def _shortfall(groups: Sequence[Group], *, tested: bool) -> str | None:
    """The first reason these groups give less than a conclusion, the gravest first (§4)."""
    faults = [
        ("no_units", any(one.units == 0 for one in groups)),
        ("no_values", any(one.n == 0 for one in groups)),
        ("too_few_units", any(one.n == 1 for one in groups)),
        ("zero_variance", any(one.about == 0.0 for one in groups)),
        ("not_tested", not tested),
        ("small_group", any(one.n < FEW for one in groups)),
        (
            "few_conversions",
            any(
                one.successes is not None and min(one.successes, one.n - one.successes) < SPARSE
                for one in groups
            ),
        ),
    ]
    return next((reason for reason, holds in faults if holds), None)


def _finding(null: float, good: str | None, lower: float, upper: float) -> str:
    """What an interval concludes; an end exactly on the null concludes nothing (§3).

    An interaction has no good side: that one effect is larger beside the other says nothing of it.
    """
    if lower > null:
        side = "higher"
    elif upper < null:
        side = "lower"
    else:
        return "inconclusive"
    if null:
        return "no_worse" if (side == "higher") == (null < 0) else "worse"
    if good is None:
        return side
    return "better" if side == good else "worse"


def _with_lift(row: Row, contrast: Contrast, groups: Sequence[Group], test: _Test) -> Row:
    """The effect relative to the average without it, by Fieller's set (§3.1)."""
    if row.effect is None:
        return row
    if row.off <= 0.0:
        return replace(row, lift_reason="nonpositive_mean")
    lift = row.effect / row.off
    if not math.isfinite(lift):
        return replace(row, lift_reason="not_representable")
    if row.effect_lower is None:
        return replace(row, lift=lift)
    quantile = _critical(test, row.n_smallest - 1) / row.off
    noise_off, noise_on = (
        quantile * quantile * math.fsum(w * w * one.variance for w, one in _with(side, groups))
        for side in (contrast.off, contrast.on)
    )
    left = 1.0 - noise_off
    if not left > 0.0:
        return replace(row, lift_reason="unreliable_lift")
    centre = (lift + noise_off) / left
    half = math.sqrt(noise_off * (1.0 + lift) ** 2 + left * noise_on) / left
    return replace(row, lift=lift, lift_lower=centre - half, lift_upper=centre + half)


def _with_lift_change(row: Row, off: Row, on: Row) -> Row:
    """The first experiment's lift with the other on, less its lift with the other off."""
    if row.effect is None:
        return row
    if off.lift is None or on.lift is None:
        return replace(row, lift_reason=off.lift_reason or on.lift_reason)
    row = replace(row, lift=on.lift - off.lift)
    if None in (row.effect_lower, off.lift_lower, on.lift_lower):
        return row
    return replace(
        row, lift_lower=on.lift_lower - off.lift_upper, lift_upper=on.lift_upper - off.lift_lower
    )


def _decision(spec: Spec, rows: Iterable[Row], sizes: SampleRatio) -> Decision:
    """The core's verdict on launching all together, from the rows that compare it (§3)."""
    metrics, judged = {metric.name: metric for metric in spec.metrics}, []
    for row in rows:
        if row.comparison != BOTH:
            continue
        good, concluded = metrics[row.metric].better, row.effect_lower is not None
        side = {"higher": "lower", "lower": "higher"}.get(good, row.finding)
        judged.append(
            Judged(
                key=Key(row.metric, BOTH),
                method="welch",
                role=row.role,
                rejected=row.finding != "inconclusive" if concluded and not row.reason else None,
                direction=good if row.finding in ("better", "no_worse") else side,
            )
        )
    return decide(spec, judged, sizes)


def _shown(metric: Metric, name: str, group: Group) -> GroupRow:
    some, spread = group.n > 0, group.n > 1
    return GroupRow(
        metric=metric.name,
        group=name,
        units=group.units,
        n=group.n,
        mean=group.base + group.rest if some else None,
        sd=math.sqrt(group.about / (group.n - 1)) if spread else None,
        successes=group.successes,
    )


# From a table to groups (§1)


class Side(NamedTuple):
    """One experiment as its column holds it."""

    name: str  # the column
    control: str
    raw: object  # control as the column spells it; None when no unit has it
    treated: str | None  # the other arm; None: no unit has another
    shares: tuple[Fraction, Fraction] | None  # planned, of off and on
    target: str | None = None  # where a compiled assignment draws it


@dataclass(frozen=True, slots=True)
class _Held:
    """The sums of every metric in every combination of arms."""

    arms: Arms
    bits: np.ndarray  # a row per combination, a column per experiment, as `_group_bits` has them
    sums: Mapping[str, list[Moments | None]]  # by metric, for each combination
    notes: tuple[Note, ...]
    backend: str | None

    @classmethod
    def of(cls, frame: nw.DataFrame, spec: Spec, names: Sequence[str]) -> "_Held":
        # No group is the control: a summary only asks that one is named.
        summary = summary_of(frame.to_native(), spec.replace(design=None, control=GROUP))
        some = [name for name, units in summary.arms.units.items() if units]
        if len(some) < 2:
            route = "data=<the table with units that are in several of the experiments>"
            reason = "all units in several experiments have the same arms, or there are none"
            refuse("too_few_arms", field="data", value=len(some), route=route, reason=reason)
        reading = read(summary, spec.replace(control=some[0]))
        here, names = [*reading.arms.units], tuple(names)
        bits = np.array([_group_bits(names, group) for group in here], dtype=np.int8)
        sums = {
            metric.name: [reading.moments.get(Slice(metric.name, group)) for group in here]
            for metric in spec.metrics
        }
        return cls(reading.arms, bits, sums, reading.notes, reading.backend)

    def group(self, metric: Metric, arms: Mapping[int, int]) -> Group:
        """The units with these arms, by the place of an experiment, whatever their others."""
        same = [self.bits[:, at] == bit for at, bit in arms.items()]
        which = np.flatnonzero(np.logical_and.reduce(same))
        counts, sums = [*self.arms.units.values()], self.sums[metric.name]
        return _pooled(sum(counts[at] for at in which), [sums[at] for at in which])


def _group_name(names: Sequence[str], bits: Sequence[int]) -> str:
    return ", ".join(
        f"{name} {'on' if bit else 'off'}" for name, bit in zip(names, bits, strict=True)
    )


@cache
def _group_bits(names: tuple[str, ...], group: str) -> tuple[int, ...]:
    """The arms a group's name says, -1 for an experiment its units are not in."""
    found = []
    for name in names:
        word, _, group = group[len(name) + 1 :].partition(", ")
        found.append({"off": 0, "on": 1, "-": -1}[word])
    return tuple(found)


def _chance(shares: Sequence[tuple[Fraction, Fraction]], bits: Sequence[int]) -> Fraction:
    """The planned share of a group: each experiment draws on its own."""
    return math.prod(
        (share[bit] for share, bit in zip(shares, bits, strict=True)), start=Fraction(1)
    )


def _declared(
    metrics: Iterable[Metric],
    alpha: float,
    unit: str | None,
    names: Sequence[str],
    *,
    scanned: bool = False,
) -> Spec:
    """What the core checks of the metrics, and what only they can be refused for here."""
    spec = Spec(metrics=metrics, alpha=alpha, unit=unit, arm=GROUP)
    for metric in spec.metrics:
        for column in metric.columns:
            if column in names:
                route = written(metric, other=column)
                reason = "it is the arm column of an experiment"
                refuse(
                    "conflicting_option", field="metrics", value=column, route=route, reason=reason
                )
        if metric.kind not in ("mean", "conversion"):
            route = "incr.mean('<a column with a number per unit>')"
            reason = "groups are compared on averages and rates per unit"
            refuse("unsupported", field="metrics", value=metric.name, route=route, reason=reason)
        given = {
            "covariate": metric.covariates or None,
            "band": metric.band,
            "days": metric.days,
            "prior": metric.prior,
            "method": metric.method,
            "margin_lift": metric.margin_lift,
        }
        given |= {"role": metric.role, "margin_diff": metric.margin_diff} if scanned else {}
        for option, value in given.items():
            if value is not None:
                route = f"{written(metric)} without {option}="
                reason = "a scan explores and decides nothing" if scanned else None
                if option == "margin_lift":
                    route += ", or margin_diff=<a loss in the metric's units>"
                refuse("unsupported", field=option, value=value, route=route, reason=reason)
    return spec


def _sides(
    data: object,
    arms: Sequence[str],
    controls: Sequence[object],
    allocations: Sequence[Mapping[object, float]] | None,
    assignment: Assigned | None,
    unit: str | None,
    *,
    most: int | None = None,
) -> tuple[list[str], list[Side], nw.DataFrame]:
    """The experiments' names, what each column holds, and the table with those columns."""
    names = _listed("arms", arms, None)
    if len(names) < 2 or len(set(names)) < len(names) or (most and len(names) > most):
        allowed = f"two {f'to {most}' if most else 'or more'} different experiments"
        route = "arms=['<column>', '<column>']"
        route += "" if most is None else ", or incr.overlap.scan for more"
        refuse("invalid_option", field="arms", value=arms, allowed=allowed, route=route)
    for name in names:
        check_text("arms", name)
    controls = [label(one) for one in _listed("controls", controls, names)]
    if None in controls:
        refuse("invalid_option", field="controls", value=None, route="controls=['<arm>', '<arm>']")
    if allocations is not None:
        allocations = _listed("allocations", allocations, names)
    frame = nw.from_native(data) if is_ibis_table(data) else open_table(data)
    targets: list[str | None] = [None] * len(names)
    if assignment is not None:
        if allocations is not None:
            route, reason = "without allocations=", "the assignment says the shares"
            refuse(
                "conflicting_option",
                field="allocations",
                value=allocations,
                route=route,
                reason=reason,
            )
        drawn = [_drawn(assignment, name) for name in names]
        targets, allocations = map(list, zip(*drawn, strict=True))
        frame = _assigned(frame, assignment, dict(zip(names, targets, strict=True)), unit)
    columns = frame.collect_schema().names()
    sides = []
    for at, (name, control) in enumerate(zip(names, controls, strict=True)):
        if name not in columns:
            route = "arms=<columns of the table>"
            refuse("unknown_column", field="arms", value=name, allowed=columns, route=route)
        planned = None if allocations is None else allocations[at]
        sides.append(_side(frame, name, control, planned, targets[at], alone=most is None))
    return list(names), sides, frame


def _listed(field: str, value: object, names: Sequence[str] | None) -> list:
    """A list with an entry for every experiment."""
    if not isinstance(value, list | tuple) or (names is not None and len(value) != len(names)):
        what = "a list" if names is None else f"a list of {len(names)}, one for each of arms="
        route = f"{field}=[<for the first experiment>, <for the second>]"
        refuse("invalid_option", field=field, value=value, allowed=what, route=route)
    return list(value)


def _side(
    frame: nw.DataFrame,
    name: str,
    control: str,
    planned: Mapping[object, float] | None,
    target: str | None,
    *,
    alone: bool,
) -> Side:
    """An experiment's two arms, refused when there are more or control is not one of them.

    With `alone` one arm will do, or none: a scan counts the pairs of such an experiment too.
    """
    column = _collected(frame.select(name).unique())[name]
    raw = {label(value): value for value in column.filter(~column.is_null()).to_list()}
    if None in raw:
        route = "arms=<columns of text, whole numbers or booleans>"
        refuse("invalid_option", field="arms", value=name, route=route)
    shares, known = None, set(raw)
    if planned is not None:
        weights = Randomized(allocation=planned).allocation
        if len(weights) != 2:
            route = f"allocations=[..., {{{control!r}: 0.5, '<the other arm>': 0.5}}, ...]"
            reason = f"{name!r} needs the share of each of its two arms"
            refuse("invalid_option", field="allocations", value=planned, route=route, reason=reason)
        for arm in sorted(known - set(weights)):
            route = "allocations=<with every arm of the table> or the table without that arm"
            refuse(
                "undeclared_arm", field="allocations", value=arm, allowed=[*weights], route=route
            )
        known |= set(weights)
    if control not in known and known:
        allowed = sorted(known)
        route = f"controls=<for {name!r} one of {', '.join(map(repr, allowed))}>"
        refuse("unknown_control", field="controls", value=control, allowed=allowed, route=route)
    others = sorted(known - {control})
    if len(others) > 1:
        route = f"a call for each arm of {name!r}, on the units of that arm and of {control!r}"
        reason = "together they would be a mixture, and not one treatment"
        details = {"arms": len(others)}
        refuse("unsupported", field="arms", value=name, route=route, reason=reason, details=details)
    if not (others or alone):
        route = "data=<the table with units of both arms> or allocations=, which names the other"
        refuse("too_few_arms", field="arms", value=name, route=route)
    if planned is not None:
        off, on = Fraction(weights[control]), Fraction(weights[others[0]])
        shares = off / (off + on), on / (off + on)
    return Side(name, control, raw.get(control), others[0] if others else None, shares, target)


def _collected(frame: nw.DataFrame | nw.LazyFrame) -> nw.DataFrame:
    """The answer in memory, also of a table in a warehouse."""
    return frame.collect() if isinstance(frame, nw.LazyFrame) else frame


def _joined(frame: nw.DataFrame, sides: Sequence[Side], least: int) -> tuple[nw.DataFrame, int]:
    """The units in at least so many of the experiments, with their combination of arms; and how
    many others there are.
    """
    words = []
    for side in sides:
        held = nw.col(side.name)
        treated = nw.when(held == side.raw).then(nw.lit(f"{side.name} off"))
        arm = nw.lit(f"{side.name} on")
        arm = arm if side.raw is None else treated.otherwise(arm)
        words.append(nw.when(held.is_null()).then(nw.lit(f"{side.name} -")).otherwise(arm))
    every = _collected(frame.select(nw.len())).item()
    inside = [(~nw.col(side.name).is_null()).cast(nw.Int64) for side in sides]
    kept = frame.filter(reduce(add, inside) >= least)
    kept = kept.with_columns(nw.concat_str(*words, separator=", ").alias(GROUP))
    return kept, every - _collected(kept.select(nw.len())).item()


def _delivered(
    frame: nw.DataFrame, sides: Sequence[Side], delivered: Sequence[str | None] | None
) -> tuple[DeliveredRow, ...]:
    """What the units of each group really got of each experiment (§6)."""
    if delivered is None:
        return ()
    names = tuple(side.name for side in sides)
    columns, found = frame.collect_schema().names(), []
    for at, (side, column) in enumerate(
        zip(sides, _listed("delivered", delivered, names), strict=True)
    ):
        if column is None:
            continue
        if column not in columns:
            route = "delivered=<columns of the table, or None for an experiment without one>"
            refuse("unknown_column", field="delivered", value=column, allowed=columns, route=route)
        counted = _collected(frame.group_by(GROUP, column).agg(nw.len().alias("(units)")))
        by_group: dict[str, Counter] = {}
        for group, arm, units in counted.select(GROUP, column, "(units)").rows():
            meant, got = side.treated if _group_bits(names, group)[at] else side.control, label(arm)
            what = "nothing" if got is None else "as_assigned" if got == meant else "other_arm"
            by_group.setdefault(group, Counter())[what] += units
        found += [
            DeliveredRow(
                group=group,
                experiment=side.name,
                **{what: held[what] for what in ("as_assigned", "other_arm", "nothing")},
            )
            for group, held in sorted(by_group.items())
        ]
    return tuple(found)


# A compiled assignment


def _drawn(assignment: Assigned, name: str) -> tuple[str, dict[str, int]]:
    """Where a configuration draws an experiment, and the weight of each of its arms."""
    known: set[str] = set()
    for target, step in assignment.targets.items():
        ends = [end for end in _ends(step) if end.experiment is not None]
        known |= {end.experiment for end in ends}
        arms = {end.arm: end.arm_bps for end in ends if end.experiment == name and end.arm}
        if arms:
            return target, arms
    route = "arms=<experiments of the assignment>"
    refuse("invalid_option", field="arms", value=name, allowed=sorted(known), route=route)


def _ends(step: object) -> list:
    """Every outcome a draw can lead to."""
    if not hasattr(step, "nexts"):
        return [step]
    return [end for one in step.nexts for end in _ends(one)]


def _assigned(
    frame: nw.DataFrame, assignment: Assigned, targets: Mapping[str, str], unit: str | None
) -> nw.DataFrame:
    """The table with each unit's arm of every experiment, null where it is in none."""
    if isinstance(frame, nw.LazyFrame):
        route = "data=<the table in memory> or arm columns, without assignment="
        reason = "arms are worked out here, unit by unit"
        refuse(
            "unsupported", field="assignment", value="a warehouse table", route=route, reason=reason
        )
    if unit is None or unit not in frame.columns:
        code, route = ("missing_option" if unit is None else "unknown_column"), "unit='<column>'"
        refuse(code, field="unit", value=unit, route=route, reason="arms are worked out from it")
    ids, columns = frame[unit].to_list(), []
    answers = {target: assignment.assign_all(target, ids) for target in {*targets.values()}}
    for name, target in targets.items():
        if name in frame.columns:
            route = (
                f"without assignment=, or the table without {name!r}; delivered= compares the two"
            )
            reason = "the table and the assignment both say it"
            refuse("conflicting_option", field="assignment", value=name, route=route, reason=reason)
        arms = [one.arm if one.experiment == name else None for one in answers[target]]
        columns.append(nw.new_series(name, arms, nw.String, backend=frame.implementation))
    return frame.with_columns(*columns)


def _shared_layer(sides: Sequence[Side]) -> str | None:
    """A layer that draws two of the experiments."""
    targets = [side.target for side in sides if side.target is not None]
    return next((one for one in targets if targets.count(one) > 1), None)
