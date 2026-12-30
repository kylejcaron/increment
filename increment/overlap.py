"""Experiments that ran on the same units: do their effects add up, or does one change the other?

Units that are in every experiment fall into groups by their arms, and each answer is a weighted sum
of the groups' averages. Section numbers are those of docs/development/methods/overlap.md.
"""

import math
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache, reduce
from itertools import permutations, product
from operator import add
from typing import TYPE_CHECKING, Any, NamedTuple

import narwhals as nw
import numpy as np
from narwhals.dependencies import is_ibis_table
from scipy import special

from increment.cells import Arms, Decision, Key, Needs, Note, Row, Slice, Verdict
from increment.columns import open_table, read_labels
from increment.design import Randomized, label
from increment.errors import (
    SHOWN,
    OutOfRange,
    check_choice,
    check_count,
    check_text,
    refuse,
    removed,
)
from increment.metrics import Metric, written
from increment.moments import Moments
from increment.numerics import ALIKE, critical, down, p_value
from increment.plan import decide
from increment.reading import read, summary_of
from increment.result import rows_with
from increment.sample_ratio import SampleRatio, check_arms
from increment.spec import Spec
from increment.tables import Piece, Printed, as_frame, as_text, as_told

__all__ = ["Overlap", "Simulation", "analyze", "scan", "simulate"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


GROUP = "(group)"  # the column of each unit's combination of arms
MOST = 5  # experiments compared at once: with six, 64 groups
# Nothing is concluded from a group with fewer units, or with fewer conversions or misses.
FEW, SPARSE = 30, 10
INTERACTION, BOTH = "interaction", "both"
_LAUNCH = ("primary", "guardrail")  # the roles a launch decision is about
_NO_LAUNCH = Decision("not_evaluated", ("incomplete_scope",))
DELIVERED = "delivered_other_arm"
ONE_BETTER, ONE_LOOKS_BETTER = "one_alone_better", "one_alone_looks_better"
REASONS = {
    "no_units": "no unit is in one of the groups",
    "no_values": "no unit of one of the groups has a value",
    "too_few_units": "a group has one unit, which has no spread",
    "zero_variance": "the values of a group are all the same, so there is no error",
    "not_tested": "it is not in compare=, so it has no interval and nothing is concluded",
    "not_representable": "it is too large a number to hold",
    "small_group": f"a group has fewer than {FEW} units: read the interval as rough",
    "few_conversions": f"a group has fewer than {SPARSE} conversions or misses: read the interval as rough",
    # Of the decision alone.
    DELIVERED: "units got another arm than the one assigned",
    ONE_BETTER: "launching one of the two alone is better than launching both",
    ONE_LOOKS_BETTER: "one of the two alone has the better average, which may be chance: both are "
    "shown to be better than neither, not than that one",
    # Of a lift alone.
    "nonpositive_mean": "the average it is relative to is zero or below",
    "unreliable_lift": "the average it is relative to is too close to zero for its noise",
}
_NO_KEYS: Mapping[str, str] = {}
NO_EFFECT = ("no_units", "no_values")
NO_ERROR = (*NO_EFFECT, "too_few_units", "zero_variance")


@dataclass(frozen=True, slots=True, kw_only=True)
class OverlapRow:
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
class Overlap(Printed):
    """The comparisons, the groups behind them, and whether all experiments can launch together."""

    rows: tuple[OverlapRow, ...]
    groups: tuple[GroupRow, ...]
    delivered: tuple[DeliveredRow, ...] = ()  # empty when `delivered` names no column
    decision: Decision  # about launching both
    sample_ratio: SampleRatio | None  # the groups' sizes beside the planned shares; None: a scan
    left_out: int  # units that are not in enough of the experiments
    notes: tuple[Note, ...] = ()
    backend: str | None = None

    def to_frame(
        self, of: str = "rows", detail: str = "default", backend: str | None = None
    ) -> Any:
        """The `rows`, the `groups` or what was `delivered` as a dataframe.

        It is of the data's own library unless `backend` names another; `detail="full"` has every
        column of the rows.
        """
        check_choice("of", of, ("rows", "groups", "delivered"))
        check_choice("detail", detail, ("default", "full"))
        kind = {"rows": OverlapRow, "groups": GroupRow, "delivered": DeliveredRow}[of]
        names = list(kind.__dataclass_fields__) if of != "rows" else self._names(detail)
        return as_frame(getattr(self, of), names, backend or self.backend)

    def row(
        self,
        *,
        metric: str | None = None,
        experiment: str | None = None,
        other: str | None = None,
        comparison: str | None = None,
    ) -> OverlapRow:
        """The one row with these keys; one may be left out when every row it leaves shares it.

        A pair's interaction, which a scan lists once, is found by its experiments in either order.
        """
        pairs = {(row.experiment, row.other) for row in self.rows if row.comparison == comparison}
        turned = other, experiment
        if comparison == INTERACTION and turned in pairs and turned[::-1] not in pairs:
            experiment, other = turned
        given = {"metric": metric, "experiment": experiment, "other": other}
        found = rows_with(self.rows, "result.row", **given, comparison=comparison)
        for name in (*given, "comparison"):
            if len({getattr(row, name) for row in found}) > 1:
                route = f"result.row(..., {name}=<one of its values in result.rows>)"
                reason = f"{len(found)} rows have the keys given"
                refuse("missing_option", field=name, value=None, route=route, reason=reason)
        return found[0]

    def _names(self, detail: str = "default") -> list[str]:
        """Twelve columns, or all of them; a scan's two further keys move two to full detail."""
        names = list(OverlapRow.__dataclass_fields__)
        scanned = any(row.experiment for row in self.rows)
        if detail == "default":
            names = names[: names.index("reason") + 1]
            names = [name for name in names if not scanned or name not in ("on", "p_value")]
        return [name for name in names if scanned or name not in ("experiment", "other")]

    def _parts(self) -> list[Piece]:
        """The rows, what an interaction not shown may still be, and what else a reader must know."""
        lines = as_told(self.rows, self._names())
        lines += _not_shown(self.rows)
        if any(
            row.comparison == BOTH and row.role in _LAUNCH and row.finding != "not_tested"
            for row in self.rows
        ):
            because = f" ({', '.join(self.decision.reasons)})" if self.decision.reasons else ""
            lines.append(f"launching both: {self.decision.verdict}{because}")
        lines += map(str, self.notes)
        pairs = {(row.experiment, row.other) for row in self.rows if row.experiment}
        if any(pair[::-1] in pairs for pair in pairs):
            lines.append("an interaction is the same from either side: each pair has it once")
        got = Counter()
        for row in self.delivered:
            got[row.experiment] += row.other_arm
        lines += [f"{name}: {units:,} units got another arm" for name, units in got.items()]
        if self.sample_ratio is None:
            lines.append("group sizes: not checked by a scan, but by analyze with allocations=")
        elif self.sample_ratio.finding == "unavailable":
            lines.append("group sizes: not checked, allocations= is not given")
        else:
            lines.append(f"group sizes: {self.sample_ratio.said}")
        if self.left_out:
            lines.append(
                f"{self.left_out:,} units are in too few of the experiments and are left out"
            )
        said = dict.fromkeys(row.reason for row in self.rows if row.reason)
        return [*lines, *(f"{reason}: {REASONS[reason]}" for reason in said)]


def _not_shown(rows: Iterable[OverlapRow]) -> list[str]:
    """How large the interactions that were not shown may still be, by metric."""
    largest: dict[str, float] = {}
    for row in rows:
        if row.comparison == INTERACTION and row.finding == "inconclusive":
            size = max(-row.effect_lower, row.effect_upper)
            largest[row.metric] = max(size, largest.get(row.metric, 0.0))
    said = "an inconclusive interaction is no proof of none; the largest that fits these data is"
    return [f"{metric}: {said} {size:.4g} per unit" for metric, size in largest.items()]


# The questions


def analyze(
    data: object,
    *,
    arms: Sequence[str],
    controls: Sequence[object],
    metrics: Iterable[Metric],
    compare: Collection[str] | Mapping[str, Collection[str]] | None = None,
    allocations: Sequence[Mapping[object, float]] | None = None,
    delivered: Sequence[str | None] | None = None,
    unit: str | None = None,
    alpha: float = 0.05,
) -> Overlap:
    """Whether the effects of two to five experiments on the same units add up.

    `data` has a row per unit and, in `arms`, a column per experiment: the unit's arm, null when it
    is not in that experiment. `controls` names each experiment's control. Use only units whose
    entry to every experiment was settled before any of them could act. Units must be independent,
    and drawn independently in each experiment, at the shares in `allocations`, if you know them.
    `unit` is the column of unit ids: without it a unit that is in several rows is not noticed, and
    counts as several. The table may lie in a warehouse.

    `compare` names the comparisons to test, for all metrics or by metric. They share `alpha`, so
    choose them before you look. Left out, it is the interaction, and launching both for a primary
    or a guardrail; with three experiments or more, everything, about the first one's effect.
    `delivered` has a column per experiment with the arm the unit really got.

    Launching both passes when it is better than launching neither on every primary, and neither
    change is shown to harm one beside the other. That is looked at also where `compare` does not
    name it, and leaves the chance of any wrong conclusion at `alpha`.

    A small group that by chance missed the rare large values looks too sure of its average. So none
    counts as less spread than all groups do on average, which finds a little less.
    """
    names, sides, frame = _sides(data, arms, controls, allocations, most=MOST)
    spec = _declared(metrics, alpha, unit, names)
    shares = None if any(side.shares is None for side in sides) else [side.shares for side in sides]
    contrasts = _contrasts(names, shares)
    tested = _tested(spec.metrics, contrasts, compare)
    places = [_bits(place, len(sides)) for place in range(2 ** len(sides))]
    if shares is not None:
        planned = {_group_name(names, bits): float(_chance(shares, bits)) for bits in places}
        spec = spec.replace(design=Randomized(allocation=planned))
    frame, left_out = _joined(frame, sides, least=len(sides))
    held = _GroupSums.of(frame, spec, names)
    test = _SharedTest.of(alpha, sum(map(len, tested.values())))
    rows, groups, alone = [], [], []
    for metric in spec.metrics:
        found = [held.group(metric, dict(enumerate(bits))) for bits in places]
        groups += [
            _shown(metric, _group_name(names, bits), one)
            for bits, one in zip(places, found, strict=True)
        ]
        found = _least_spread(found)
        rows += _rows(metric, contrasts, found, test, tested[metric.name])
        alone += _one_alone(metric, contrasts, found, test, rows)
    got = _delivered(frame, sides, delivered)
    sizes = check_arms(held.arms)
    # The launch decision needs a both row of a primary or guardrail; without one the scope is incomplete.
    launch = any(BOTH in tested[one.name] for one in spec.metrics if one.role in _LAUNCH)
    decision = _decision(spec, rows, sizes, alone) if launch else _NO_LAUNCH
    if any(row.other_arm for row in got):
        reasons = tuple(sorted({*decision.reasons, DELIVERED}))
        decision = Decision("not_evaluated", reasons, decision.metrics)
    return Overlap(
        rows=tuple(rows),
        groups=tuple(groups),
        delivered=got,
        decision=decision,
        sample_ratio=sizes,
        left_out=left_out,
        notes=(*held.notes, *(one.note(names, tested[one.row.metric]) for one in alone)),
        backend=held.backend,
    )


def scan(
    data: object,
    *,
    arms: Sequence[str],
    controls: Sequence[object],
    metrics: Iterable[Metric],
    experiment: str | None = None,
    unit: str | None = None,
    alpha: float = 0.05,
) -> Overlap:
    """Which of many experiments change each other's effect: every pair, on the units in both.

    The table and `unit` are those of `analyze`. Each experiment's effect is compared with each other
    one off and on. The difference between the two, the interaction, is the same from either side,
    so each pair has it once. All these tests share `alpha`; with `experiment`, only what changes
    that one's effect is looked at. Name every experiment you would have looked at, also one with
    few units.
    """
    names, sides, frame = _sides(data, arms, controls, None)
    spec = _declared(metrics, alpha, unit, names, scanned=True)
    if experiment is not None:
        check_choice("experiment", experiment, names)
    frame, left_out = _joined(frame, sides, least=2)
    held = _GroupSums.of(frame, spec, names)
    pairs = [
        (one, other)
        for one, other in permutations(range(len(names)), 2)
        if experiment in (None, names[one])
    ]
    contrasts = _pair_contrasts()
    asked = [contrast.name for contrast in contrasts]
    places = [_bits(place, 2) for place in range(4)]
    # Two effects for each order of a pair, and one interaction, which both orders share.
    count = 2 * len(pairs) + len({frozenset(pair) for pair in pairs})
    test = _SharedTest.of(alpha, count * len(spec.metrics))
    rows, groups = [], []
    for metric in spec.metrics:
        known: dict[tuple[int, int], list[GroupValues]] = {}
        for one, other in pairs:
            keys = {"experiment": names[one], "other": names[other]}
            turned = (other, one) in known  # the same groups, named the other way round
            if turned:
                found = [known[other, one][at] for at in (0, 2, 1, 3)]
            else:
                found = [held.group(metric, {one: a, other: b}) for a, b in places]
                pair = names[one], names[other]
                groups += [
                    _shown(metric, _group_name(pair, bits), group)
                    for bits, group in zip(places, found, strict=True)
                ]
                found = known[one, other] = _least_spread(found)
            rows += _rows(metric, contrasts[:2] if turned else contrasts, found, test, asked, keys)
    return Overlap(
        rows=tuple(rows),
        groups=tuple(groups),
        decision=_NO_LAUNCH,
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
class Simulation(Printed):
    """What to expect of a run of this size, if the outcomes are as imagined."""

    rows: tuple[Chance, ...]
    launches: float | None  # the share of runs that pass launching both; None: no primary tests it
    expected: Mapping[str, float]  # group -> units
    units: int
    runs: int
    seed: int
    backend: str | None = None

    def to_frame(self, backend: str | None = None) -> Any:
        """The rows as a dataframe, in the data's own library unless `backend` names another."""
        return as_frame(self.rows, list(Chance.__dataclass_fields__), backend or self.backend)

    def _parts(self) -> list[Piece]:
        lines: list[Piece] = [as_text(self.rows, list(Chance.__dataclass_fields__))]
        sizes = ", ".join(f"{group}: {size:,.0f}" for group, size in self.expected.items())
        lines.append(f"units expected: {sizes}")
        if self.launches is not None:
            lines.append(f"launching both passes in {self.launches:.1%} of runs")
        return lines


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
    names, sides, frame = _sides(data, arms, controls, allocations, most=MOST)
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
    chances = [float(_chance(shares, bits)) for bits in places]
    asked = [
        (at, metric, contrast)
        for at, metric in enumerate(spec.metrics)
        for contrast in contrasts
        if contrast.name in tested[metric.name]
    ]
    test, rng = _SharedTest.of(alpha, len(asked)), np.random.default_rng(seed)
    found, ready, launched = [0] * len(asked), [0] * len(asked), 0
    for _ in range(runs):
        drawn = [
            _repeated(spec.metrics, values, rng.multinomial(size, rows / rows.sum()))
            for (values, rows), size in zip(imagined, rng.multinomial(units, chances), strict=True)
        ]
        by_metric = [_least_spread(groups) for groups in zip(*drawn, strict=True)]
        rows = [_row(metric, contrast, by_metric[at], test) for at, metric, contrast in asked]
        for place, (row, (_, metric, contrast)) in enumerate(zip(rows, asked, strict=True)):
            ready[place] += row.effect_lower is not None and row.reason is None
            found[place] += row.finding in _sought(metric, contrast)
        alone = [
            one
            for metric, groups in zip(spec.metrics, by_metric, strict=True)
            for one in _one_alone(metric, contrasts, groups, test, rows)
        ]
        sizes = SampleRatio({}, None, "consistent")
        launched += _decision(spec, rows, sizes, alone).verdict == "pass"
    whole = [_repeated(spec.metrics, *one) for one in imagined]
    decides = any(BOTH in tested[one.name] for one in spec.metrics if one.role == "primary")
    return Simulation(
        rows=tuple(
            _chance_row(metric, contrast, [one[at] for one in whole], hits, enough / runs, runs)
            for (at, metric, contrast), hits, enough in zip(asked, found, ready, strict=True)
        ),
        launches=launched / runs if decides else None,
        expected={
            _group_name(names, bits): units * chance
            for bits, chance in zip(places, chances, strict=True)
        },
        units=units,
        runs=runs,
        seed=seed,
        backend=backend,
    )


def _imagined(
    frame: nw.DataFrame, spec: Spec, groups: Sequence[str]
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str | None]:
    """The different units of every group, a row each with a column per metric, and how many rows of
    the table each has.
    """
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
    found = [
        np.unique(values[reading.units.arm == name], axis=0, return_counts=True) for name in groups
    ]
    return found, reading.backend


def _repeated(
    metrics: Sequence[Metric], values: np.ndarray, many: np.ndarray
) -> list["GroupValues"]:
    """The group by metric, when each unit occurs so many times."""
    units, none = int(many.sum()), np.zeros(len(many))
    return [
        _pooled(metric, units, np.column_stack([many, column, none, none, many * column]))
        for metric, column in zip(metrics, values.T, strict=True)
    ]


def _sought(metric: Metric, contrast: "GroupWeights") -> tuple[str, ...]:
    """The findings a run is hoped to give (§7 step 6)."""
    if metric.margin_diff is not None and contrast.averages:
        return ("no_worse",)
    if metric.better is not None and contrast.averages:
        return ("better",)
    return "better", "worse", "higher", "lower"


def _chance_row(
    metric: Metric,
    contrast: "GroupWeights",
    groups: Sequence["GroupValues"],
    hits: int,
    ready: float,
    runs: int,
) -> Chance:
    """`groups` are the outcomes imagined, whose comparison is the truth."""
    truth = _row(metric, contrast, groups, None).effect
    spread = max(math.sqrt(one.variance) + abs(one.base + one.rest) / 1e3 for one in groups)
    truth = 0.0 if abs(truth) <= 1e-12 * spread else truth  # what decimals leave of nothing
    good = 1.0 if metric.better == "higher" else -1.0
    several = len(_sought(metric, contrast)) > 1
    there = truth != 0.0 if several else good * (truth - _null(metric, contrast)) > 0.0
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


class GroupWeights(NamedTuple):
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


def _signed(name: str, count: int, fixed: Mapping[int, int]) -> GroupWeights:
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
    return GroupWeights(name, tuple(off), tuple(on))


def _contrasts(
    names: Sequence[str], shares: Sequence[tuple[Fraction, Fraction]] | None
) -> list[GroupWeights]:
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
            other, places = others[0], [_bits(place, 2) for place in range(4)]
            off, on = (
                tuple(float(shares[other][bits[other]]) * (bits[at] == arm) for bits in places)
                for arm in (0, 1)
            )
            found.append(GroupWeights(f"{names[at]} with {names[other]} as planned", off, on))
    if count == 2:
        found.append(GroupWeights(BOTH, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))
    else:
        last = count - 1
        for bit in (0, 1):
            name = f"{INTERACTION} with {names[last]} {word[bit]}"
            found.append(_signed(name, count, {last: bit}))
    return [*found, _signed(INTERACTION, count, {})]


def _pair_contrasts() -> list[GroupWeights]:
    """What a scan asks of each pair."""
    found = [_signed(f"other {word}", 2, {1: bit}) for bit, word in enumerate(("off", "on"))]
    return [*found, _signed(INTERACTION, 2, {})]


def _tested(
    metrics: Sequence[Metric], contrasts: Sequence[GroupWeights], compare: object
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


class GroupValues(NamedTuple):
    """One metric in one combination of arms. The average is `base + rest`: kept apart, a large
    offset takes no digits from a difference (§9).
    """

    units: int
    n: int
    base: float = 0.0
    rest: float = 0.0
    variance: float = 0.0  # of the values, not of their average
    successes: int | None = None


def _least_spread(groups: Sequence[GroupValues]) -> list[GroupValues]:
    """The groups, none with less variance than all units have about their own group's average; one
    without any keeps none, and its rows say so (§3.2).
    """
    free = [max(one.n - 1, 0) for one in groups]
    least = math.fsum(n * one.variance for n, one in zip(free, groups, strict=True))
    least /= max(sum(free), 1)
    return [
        one._replace(variance=max(one.variance, least)) if one.variance else one for one in groups
    ]


class _SharedTest(NamedTuple):
    """What each of the comparisons that share `alpha` is tested at."""

    count: int
    level: float  # rounded down; 0.0 when no float is small enough
    confidence: float

    @classmethod
    def of(cls, alpha: float, count: int) -> "_SharedTest":
        return cls(count, down(Fraction(alpha) / count), 1.0 - alpha / count)


def _null(metric: Metric, contrast: GroupWeights) -> float:
    """What the comparison is tested against: the loss a margin tolerates, with its sign.

    Only an averaged effect has a margin; an interaction is tested against 0 whatever the margin.
    """
    if metric.margin_diff is None or not contrast.averages:
        return 0.0
    return -metric.margin_diff if metric.better == "higher" else metric.margin_diff


def _rows(
    metric: Metric,
    contrasts: Sequence[GroupWeights],
    groups: Sequence[GroupValues],
    test: _SharedTest,
    tested: Collection[str],
    keys: Mapping[str, str] = _NO_KEYS,
) -> list[OverlapRow]:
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


def _row(
    metric: Metric,
    contrast: GroupWeights,
    groups: Sequence[GroupValues],
    test: _SharedTest | None,
    keys: Mapping[str, str] = _NO_KEYS,
) -> OverlapRow:
    """One comparison on the metric's own scale; `test` is None when it is not tested."""
    used = [(w, one) for w, one in zip(contrast.weights, groups, strict=True) if w]
    sizes = [one.n for _, one in used]
    reason = _shortfall([one for _, one in used], tested=test is not None)
    row = OverlapRow(
        metric=metric.name,
        comparison=contrast.name,
        finding="not_tested" if test is None else "unavailable",
        reason=reason,
        lift_reason=reason,
        role=metric.role,
        n=sum(sizes),
        n_smallest=min(sizes),
        **keys,
    )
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
    parts = [(w * w * one.variance / one.n, one.n - 1) for w, one in used]
    total = math.fsum(part for part, _ in parts)
    if not total:  # a spread whose square is below the floats
        return replace(row, reason="zero_variance")
    se = math.sqrt(total)
    df = 1.0 / math.fsum((part / total) ** 2 / free for part, free in parts)
    row = replace(row, se=se, df=df)
    if test is None:
        return row
    half = _critical(test, df) * se
    lower, upper = effect - half, effect + half
    if not (math.isfinite(lower) and math.isfinite(upper)):
        return replace(row, reason="not_representable")
    null = _null(metric, contrast)
    p = p_value((effect - null) / se, df, "two-sided")
    good = metric.better if contrast.averages else None
    finding = "inconclusive" if reason else _finding(null, good, lower, upper)
    return replace(
        row,
        effect_lower=lower,
        effect_upper=upper,
        confidence=test.confidence,
        p_value=p,
        p_adjusted=min(1.0, test.count * p),
        finding=finding,
    )


def _with(
    weights: Sequence[float], groups: Sequence[GroupValues]
) -> Iterable[tuple[float, GroupValues]]:
    return ((w, one) for w, one in zip(weights, groups, strict=True) if w)


def _critical(test: _SharedTest, df: float) -> float:
    """The Student-t value of an interval's ends, infinite when no float holds it."""
    try:
        return critical(test.level / 2.0, df)
    except OutOfRange:
        return math.inf


def _shortfall(groups: Sequence[GroupValues], *, tested: bool) -> str | None:
    """The first reason these groups give less than a conclusion, the gravest first (§4)."""
    faults = [
        ("no_units", any(one.units == 0 for one in groups)),
        ("no_values", any(one.n == 0 for one in groups)),
        ("too_few_units", any(one.n == 1 for one in groups)),
        ("zero_variance", any(one.variance == 0.0 for one in groups)),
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

    An interaction has no good side and no margin: that one effect is larger beside the other says
    nothing of it.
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


def _with_lift(
    row: OverlapRow, contrast: GroupWeights, groups: Sequence[GroupValues], test: _SharedTest
) -> OverlapRow:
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
    square = quantile * quantile  # quantile**2 raises where this is infinite
    noise_off, noise_on = (
        square * math.fsum(w * w * one.variance / one.n for w, one in _with(side, groups))
        for side in (contrast.off, contrast.on)
    )
    left = 1.0 - noise_off
    if not left > 0.0:
        return replace(row, lift_reason="unreliable_lift")
    centre = (lift + noise_off) / left
    half = math.sqrt(noise_off * (1.0 + lift) ** 2 + left * noise_on) / left
    return replace(row, lift=lift, lift_lower=centre - half, lift_upper=centre + half)


def _with_lift_change(row: OverlapRow, off: OverlapRow, on: OverlapRow) -> OverlapRow:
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


class _OneAlone(NamedTuple):
    """A primary on which one change alone is better than both, or looks it."""

    code: str  # which of the two
    place: int  # of that change's experiment
    row: OverlapRow  # the other change's effect beside it: both, less the one alone

    def note(self, names: Sequence[str], tested: Collection[str]) -> Note:
        """What a reader of the verdict must know, and the comparison that has its interval."""
        row, shown = self.row, self.code == ONE_BETTER
        message = f"{names[self.place]} alone {'is' if shown else 'looks'} better than both, "
        message += f"{row.off:.4g} against {row.on:.4g} per unit"
        message += ": do not launch both. " if shown else ", which may be chance. "
        if row.comparison in tested:
            message += f"See {row.comparison!r}"
        else:
            message += f"For the interval, ask for compare={[*tested, row.comparison]}"
        return Note(self.code, message, row.metric)


def _one_alone(
    metric: Metric,
    contrasts: Sequence[GroupWeights],
    groups: Sequence[GroupValues],
    test: _SharedTest,
    rows: Iterable[OverlapRow],
) -> list[_OneAlone]:
    """The change that does best without the other, if both together pass and it beats them.

    Tested whether asked for or not: once `both` is concluded, its share of `alpha` pays for the
    lower ends of these two intervals (§3.3).
    """
    if metric.role != "primary" or not any(
        (row.metric, row.comparison) == (metric.name, BOTH)
        and row.finding in ("better", "no_worse")
        for row in rows
    ):
        return []
    found, good = [], 1.0 if metric.better == "higher" else -1.0
    for contrast in contrasts:
        if contrast.name == BOTH or contrast.on != (0.0, 0.0, 0.0, 1.0):
            continue
        row = _row(metric, contrast, groups, test)
        if row.effect is not None and good * (row.effect - _null(metric, contrast)) < 0.0:
            code = ONE_BETTER if row.finding == "worse" else ONE_LOOKS_BETTER
            place = _bits(contrast.off.index(1.0), 2).index(1)
            found.append((code == ONE_LOOKS_BETTER, good * row.effect, _OneAlone(code, place, row)))
    return [min(found, key=lambda one: one[:2])[2]] if found else []


def _decision(
    spec: Spec, rows: Iterable[OverlapRow], sizes: SampleRatio, alone: Iterable[_OneAlone]
) -> Decision:
    """The core's verdict on launching all together, from the rows that compare it (§3), which one
    change alone can turn into a block (§3.3).
    """
    metrics, judged = {metric.name: metric for metric in spec.metrics}, []
    for row in rows:
        if row.comparison != BOTH:
            continue
        good, concluded = metrics[row.metric].better, row.effect_lower is not None
        side = {"higher": "lower", "lower": "higher"}.get(good, row.finding)
        judged.append(
            Row(
                key=Key(row.metric, BOTH),
                method="welch",
                role=row.role,
                rejected=row.finding != "inconclusive" if concluded and not row.reason else None,
                direction=good if row.finding in ("better", "no_worse") else side,
            )
        )
    decision = decide(spec, judged, sizes)
    by_code: dict[str, tuple[str, ...]] = {}
    for one in alone:
        by_code[one.code] = (*by_code.get(one.code, ()), one.row.metric)
    if not by_code:
        return decision
    # As `primary_worse` does, it blocks unless a primary has no test at all.
    stops = ONE_BETTER in by_code and "primary_unavailable" not in decision.reasons
    verdict = "block" if stops else decision.verdict
    if verdict == "block":  # what only looks better is no reason for one; its note stays
        by_code.pop(ONE_LOOKS_BETTER, None)
    reasons = tuple(sorted({*decision.reasons, *by_code}))
    whole = Verdict(verdict, reasons, {**decision.metrics, **by_code})
    return Decision(whole.verdict, whole.reasons, whole.metrics, {BOTH: whole})


def _shown(metric: Metric, name: str, group: GroupValues) -> GroupRow:
    return GroupRow(
        metric=metric.name,
        group=name,
        units=group.units,
        n=group.n,
        mean=group.base + group.rest if group.n else None,
        sd=math.sqrt(group.variance) if group.n > 1 else None,
        successes=group.successes,
    )


# From a table to groups (§1)


class Side(NamedTuple):
    """One experiment as its column holds it."""

    name: str  # the column
    control: str
    treated: str | None  # the other arm; None: no unit has another
    spelled: Mapping[str, object]  # each arm that units have -> the value of the column
    shares: tuple[Fraction, Fraction] | None  # planned, of off and on


@dataclass(frozen=True, slots=True)
class _GroupSums:
    """The sums of every metric in every combination of arms."""

    arms: Arms
    units: np.ndarray  # in each combination
    bits: np.ndarray  # a row per combination, a column per experiment, as `_group_bits` has them
    sums: Mapping[str, np.ndarray]  # by metric: what `_summed` keeps, in each combination
    notes: tuple[Note, ...]
    backend: str | None

    @classmethod
    def of(cls, frame: nw.DataFrame, spec: Spec, names: Sequence[str]) -> "_GroupSums":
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
            metric.name: np.array(
                [_summed(reading.moments.get(Slice(metric.name, group))) for group in here]
            )
            for metric in spec.metrics
        }
        units = np.array([*reading.arms.units.values()])
        return cls(reading.arms, units, bits, sums, reading.notes, reading.backend)

    def group(self, metric: Metric, arms: Mapping[int, int]) -> GroupValues:
        """The units with these arms, by the place of an experiment, whatever their others."""
        which = np.logical_and.reduce([self.bits[:, at] == bit for at, bit in arms.items()])
        return _pooled(metric, int(self.units[which].sum()), self.sums[metric.name][which])


def _pooled(metric: Metric, units: int, parts: np.ndarray) -> GroupValues:
    """Units of several parts together; each is a row as `_summed` makes it."""
    parts = parts[parts[:, 0] > 0]
    if not len(parts):
        return GroupValues(units, 0)
    n, at, rest, within, ones = parts.T
    total, base = n.sum(), at.min()
    away = at - base + rest
    mean = n @ away / total
    variance = (within.sum() + n @ (away - mean) ** 2) / max(total - 1, 1)
    if math.sqrt(variance) <= ALIKE * abs(base + mean):
        variance = 0.0  # one value, but for its rounding
    successes = int(ones.sum()) if metric.kind == "conversion" else None
    return GroupValues(units, int(total), float(base), float(mean), float(variance), successes)


def _summed(one: Moments | None) -> tuple[float, ...]:
    """Units, their average in two parts, their squares about it, and successes."""
    if one is None or not one.n:
        return (0.0,) * 5
    rest = one.c1[0] / one.n
    within = max(one.c2[0][0] - one.n * rest * rest, 0.0)  # 0 when they are all the same
    return one.n, one.ref[0], rest, within, one.successes or 0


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
            if metric.index is not None:
                route = f"without {written(metric)}"
            else:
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
    columns = frame.collect_schema().names()
    sides = []
    for at, (name, control) in enumerate(zip(names, controls, strict=True)):
        if name not in columns:
            route = "arms=<columns of the table>"
            refuse("unknown_column", field="arms", value=name, allowed=columns, route=route)
        planned = None if allocations is None else allocations[at]
        sides.append(_side(frame, name, control, planned, alone=most is None))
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
    *,
    alone: bool,
) -> Side:
    """An experiment's two arms, refused when there are more or control is not one of them.

    With `alone` one arm will do, or none: a scan counts the pairs of such an experiment too.
    """
    spelled = read_labels(_collected(frame.select(name).unique())[name])
    shares, known = None, set(spelled)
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
        allowed, one = None, f"its {len(known)} labels"  # so many: perhaps no column of arms
        if len(known) <= SHOWN:
            allowed, one = sorted(known), ", ".join(map(repr, sorted(known)))
        route = f"controls=<for {name!r} one of {one}>"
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
    return Side(name, control, others[0] if others else None, spelled, shares)


def _collected(frame: nw.DataFrame | nw.LazyFrame) -> nw.DataFrame:
    """The answer in memory, also of a table in a warehouse."""
    return frame.collect() if isinstance(frame, nw.LazyFrame) else frame


def _joined(frame: nw.DataFrame, sides: Sequence[Side], least: int) -> tuple[nw.DataFrame, int]:
    """The units in at least so many of the experiments, with their combination of arms; and how
    many others there are.
    """
    words, inside = [], []
    for side in sides:
        word = nw.lit(f"{side.name} -")
        for arm, said in ((side.control, "off"), (side.treated, "on")):
            if arm in side.spelled:
                has = nw.col(side.name) == side.spelled[arm]
                word = nw.when(has).then(nw.lit(f"{side.name} {said}")).otherwise(word)
        words.append(word)
        member = nw.col(side.name).is_in([*side.spelled.values()])
        inside.append(nw.when(member).then(nw.lit(1)).otherwise(nw.lit(0)))
    every = int(_collected(frame.select(nw.len())).item())
    kept = frame.filter(reduce(add, inside) >= least)
    kept = kept.with_columns(nw.concat_str(*words, separator=", ").alias(GROUP))
    return kept, every - int(_collected(kept.select(nw.len())).item())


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
        both = frame.select(nw.col(GROUP).alias("group"), nw.col(column).alias("got"))
        counted = _collected(both.group_by("group", "got").agg(nw.len().alias("units")))
        by_group: dict[str, Counter] = {}
        for group, arm, units in counted.select("group", "got", "units").rows():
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


if not TYPE_CHECKING:
    __getattr__ = removed(__name__)
