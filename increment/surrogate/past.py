"""The check on past experiments: how far an index's gap to the outcome lies, arm by arm.

Each arm's sums of the outcome and the index's inputs give every effect and error, with the
weights taken as known; only the row's own call includes the weights' error (spec §5.3).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import reduce
from operator import add
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np

from increment import compare, pool
from increment.analysis import needs_of
from increment.cells import Cell, Test
from increment.errors import IncrementError, refuse
from increment.metrics import long_term
from increment.moments import Moments, covariance, weighted
from increment.moments import mean as mean_of
from increment.numerics import critical
from increment.plan import first_test
from increment.reading import read
from increment.result import as_plain
from increment.spec import Spec
from increment.summary import Summary
from increment.tables import Printed, as_frame

if TYPE_CHECKING:  # index.py imports this module, so the index and unit load inside functions
    from increment.surrogate.index import Index

GAP = "gap"  # the metric the experiments are read as, measuring the outcome and the inputs
ALPHA = 0.05


class ArmGap(NamedTuple):
    """One treatment arm of one experiment; every error is of its users alone."""

    experiment: str
    arm: str
    n_control: int
    n_treatment: int
    outcome_diff: float | None
    outcome_diff_se: float | None
    index_diff: float | None
    index_diff_se: float | None
    gap_diff_se: float | None  # of outcome_diff - index_diff
    outcome_log: float | None  # None where a mean is not positive
    outcome_log_se: float | None
    index_log: float | None
    index_log_se: float | None
    gap_log_se: float | None
    outcome_call: str  # "higher", "lower" or "inconclusive", at the check's alpha
    index_call: str  # what the row would have said, its weights' error included
    reason: str | None = None  # why there is no estimate, when there is none


class ExperimentGap(NamedTuple):
    """One experiment's gap, its treatment arms added up."""

    experiment: str
    arms: int
    n_control: int
    n_treatment: int
    diff: float | None  # the gap in the outcome's units
    diff_se: float | None
    log: float | None  # the gap of the lifts, on the log scale
    log_se: float | None
    level: float | None  # control's mean outcome over its mean index, less one
    level_se: float | None
    reason: str | None = None

    @property
    def lift(self) -> float | None:
        """The gap of the lifts as a relative lift."""
        return None if self.log is None else math.expm1(self.log)

    @property
    def log_lift_se(self) -> float | None:
        return self.log_se


class Pooled(NamedTuple):
    """The gaps pooled over experiments; a gap of the lifts is on the log scale."""

    experiments: int
    mean: float | None  # this and the next four: None below pool.FEWEST experiments
    lower: float | None
    upper: float | None
    spread: float | None  # the standard deviation between experiments
    q_p_value: float | None  # of "no spread"
    beyond: float  # the share of arms whose gap lies beyond its own error


@dataclass(frozen=True, slots=True, repr=False)
class IndexCheck(Printed):
    """How an index did on past experiments: each treatment arm's gap, and each experiment's."""

    columns: tuple[str, ...]  # of the index checked
    constant: float
    weights: tuple[float, ...]
    alpha: float
    better: str | None
    arms: tuple[ArmGap, ...]
    experiments: tuple[ExperimentGap, ...]

    kind: ClassVar[str] = "check"

    def __add__(self, other: "IndexCheck") -> "IndexCheck":
        """The checks of two experiment sets, of one index."""
        if (self.columns, self.constant, self.weights, self.alpha, self.better) != (
            other.columns,
            other.constant,
            other.weights,
            other.alpha,
            other.better,
        ):
            route = "check both with the same index and options"
            refuse("conflicting_option", field="index", value=other.columns, route=route)
        named = {one.experiment for one in self.experiments}
        again = sorted(named & {one.experiment for one in other.experiments})
        if again:
            route = "give each experiment one name"
            refuse("conflicting_option", field="experiments", value=again, route=route)
        return replace(
            self,
            arms=self.arms + other.arms,
            experiments=self.experiments + other.experiments,
        )

    def pooled(self, scale: str = "lift") -> Pooled:
        """The gaps pooled over experiments, on the log scale for a lift; or "diff"."""
        if scale == "lift":
            gaps = [(one.log, one.log_se) for one in self.experiments if one.log is not None]
            arms = [(a.outcome_log, a.index_log, a.gap_log_se) for a in self.arms]
            arms = [(o - i, se) for o, i, se in arms if o is not None and i is not None and se]
        else:
            gaps = [(one.diff, one.diff_se) for one in self.experiments if one.diff is not None]
            arms = [
                (a.outcome_diff - a.index_diff, a.gap_diff_se)
                for a in self.arms
                if a.outcome_diff is not None and a.index_diff is not None and a.gap_diff_se
            ]
        share = (
            sum(abs(gap) > critical(self.alpha / 2, None) * se for gap, se in arms) / len(arms)
            if arms
            else 0.0
        )
        if len(gaps) < pool.FEWEST:
            return Pooled(len(gaps), None, None, None, None, None, share)
        y = np.array([gap for gap, _ in gaps])
        v = np.array([se**2 for _, se in gaps])
        found = pool.spread_of(y, v, self.alpha)
        mean, lower, upper, _ = pool.pooled_mean(y, v, found.tau2, self.alpha)
        spread = math.sqrt(found.tau2)
        return Pooled(len(gaps), mean, lower, upper, spread, found.p_value, share)

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per experiment, with its lift and its gap, as a dataframe."""
        names = (
            "experiment",
            "arms",
            "n_control",
            "n_treatment",
            "lift",
            "log_lift_se",
            "diff",
            "diff_se",
            "level",
            "level_se",
        )
        return as_frame(self.experiments, names, backend, ExperimentGap)

    def to_dict(self) -> dict[str, object]:
        """The check as plain data."""
        return as_plain(self)

    def _parts(self):
        yield f"Checked on {len(self.experiments)} experiments, {len(self.arms)} arms."
        for scale in ("lift", "diff"):
            yield _pooled_line(self.pooled(scale), scale)
        yield from _call_lines(self)


def _pooled_line(pooled: Pooled, scale: str) -> str:
    if pooled.mean is None:
        return (
            f"{pooled.experiments} experiments: too few for an average of the {scale} gap; "
            f"{pooled.beyond:.0%} of arms lie beyond their own error."
        )
    shown = math.expm1(pooled.mean) if scale == "lift" else pooled.mean
    return (
        f"The {scale} gap on average is {shown:.3g} over {pooled.experiments} experiments, "
        f"with spread {pooled.spread:.3g}; {pooled.beyond:.0%} of arms lie beyond their error."
    )


def _call_lines(check: IndexCheck) -> list[str]:
    calls = ("higher", "lower", "inconclusive")
    arms = check.arms
    if not arms:
        return []
    agree = sum(a.outcome_call == a.index_call for a in arms) / len(arms)
    chance = (
        sum(
            sum(a.outcome_call == c for a in arms) * sum(a.index_call == c for a in arms)
            for c in calls
        )
        / len(arms) ** 2
    )
    lines = [f"Outcome and index agree on {agree:.0%} of arms; by chance {chance:.0%}."]
    if check.better is not None:
        lines.append(_launch_line(arms, check.better))
    return lines


def _launch_line(arms: Sequence[ArmGap], better: str) -> str:
    said_index = [a for a in arms if a.index_call == better]
    said_outcome = [a for a in arms if a.outcome_call == better]
    precision = (
        sum(a.outcome_call == better for a in said_index) / len(said_index) if said_index else None
    )
    recall = (
        sum(a.index_call == better for a in said_outcome) / len(said_outcome)
        if said_outcome
        else None
    )
    shown = "n/a" if precision is None else f"{precision:.0%}"
    shown_recall = "n/a" if recall is None else f"{recall:.0%}"
    return f"Launch call {better!r}: precision {shown}, recall {shown_recall}."


def check(
    index: Any,
    experiments: Mapping[str, Any],
    spec: Spec | None = None,
    *,
    better: str | None = None,
    missing: str = "refuse",
    **keywords: Any,
) -> IndexCheck:
    """The index's gap to each experiment's outcome, arm by arm, on past experiments."""
    from increment.surrogate import unit

    if spec is not None and not isinstance(spec, Spec):
        refuse("invalid_option", field="spec", value=spec, route="spec=incr.Spec(...)")
    for name in ("by", "date"):
        if keywords.get(name) is not None:
            routes = {
                "by": "without it",
                "date": "a table with one row per user, or a warehouse",
            }
            refuse("unsupported", field=name, value=keywords[name], route=routes[name])
    if "metrics" in keywords:
        route = "check reads the index's outcome itself"
        refuse("conflicting_option", field="metrics", value=keywords["metrics"], route=route)
    metric = long_term(_gap_columns(index), name=GAP, missing=missing)
    spec = (spec or Spec()).adding(metrics=[metric], **keywords)
    unit.check(spec)
    alpha = spec.alpha if isinstance(spec.alpha, float) else ALPHA
    arms: list[ArmGap] = []
    gaps: list[ExperimentGap] = []
    for name, table in experiments.items():
        if isinstance(table, Summary):
            route = "the table or the warehouse"
            refuse("unsupported", field="experiments", value=name, route=route)
        try:
            reading = read(table, spec, needs_of(table, spec))
        except IncrementError as found:
            reason = f"in experiment {name!r}: {found.reason or found}"
            refuse(
                found.code,
                field=found.field,
                value=found.value,
                allowed=found.allowed,
                route=found.route,
                reason=reason,
                details=found.details,
            )
        rows = list(reading.pairs(GAP))
        arm_rows, gap = _experiment(name, rows, index, metric, spec, alpha)
        arms.extend(arm_rows)
        gaps.append(gap)
    return IndexCheck(
        columns=index.columns,
        constant=index.constant,
        weights=index.weights,
        alpha=alpha,
        better=better,
        arms=tuple(arms),
        experiments=tuple(gaps),
    )


def _gap_columns(index: "Index") -> "Index":
    """The index as a long-term metric whose columns are the outcome and the index's inputs."""
    from increment.surrogate.index import Index

    short = (index.outcome, *index.short_term)
    return Index(
        outcome=index.outcome,
        short_term=short,
        covariate=index.covariate,
        constant=0.0,
        weights=(),
        covariance=(),
    )


def _experiment(
    name: str,
    rows: list,
    index: "Index",
    metric: Any,
    spec: Spec,
    alpha: float,
) -> tuple[list[ArmGap], ExperimentGap]:
    """Each arm's gap and the experiment's, from the sums of the metric's columns."""
    control = next((c for _, c, _ in rows if c is not None), None)
    treated = [(key, t) for key, _, t in rows]
    test = replace(first_test(metric, spec, max(len(treated), 1)), level=alpha)
    arm_rows = []
    pooled_treated = []
    for key, treatment in treated:
        if treatment is not None:
            pooled_treated.append(treatment)
        arm_rows.append(_arm(name, key, control, treatment, index, test))
    arm_rows = [row for row in arm_rows if row is not None]
    summed = reduce(add, pooled_treated) if pooled_treated else None
    gap = _gap_of(name, rows[0][0] if rows else None, control, summed, index, len(treated))
    return arm_rows, gap


def _arm(name, key, control, treatment, index, test):
    """One arm's row: the outcome, the index, the gap, and each call."""
    from increment.surrogate import unit

    if control is None or treatment is None:
        return ArmGap(
            name,
            key.arm,
            0 if control is None else control.n,
            0 if treatment is None else treatment.n,
            *([None] * 10),
            "inconclusive",
            "inconclusive",
            "no_units",
        )
    weights = [(j + 1, w) for j, w in enumerate(index.weights)]
    outcome = unit.estimates(key, control, treatment, [(0, 1.0)])
    index_point = unit.estimates(key, control, treatment, weights, index.constant)
    index_row = unit.estimates(
        key,
        control,
        treatment,
        weights,
        index.constant,
        covariance=index.covariance,
        units=index.units,
    )
    gap = unit.estimates(
        key,
        control,
        treatment,
        [(0, 1.0), *((j + 1, -w) for j, w in enumerate(index.weights))],
        -index.constant,
    )
    if any(isinstance(found, Cell) for found in (outcome, index_point, gap)):
        found = next(f for f in (outcome, index_point, gap) if isinstance(f, Cell))
        return ArmGap(
            name,
            key.arm,
            control.n,
            treatment.n,
            *([None] * 10),
            "inconclusive",
            "inconclusive",
            found.reason,
        )
    o_known, o_log, o_diff, _ = outcome
    i_known, i_log, i_diff, _ = index_point
    _, _, g_diff, _ = gap
    log_gap = _lift_difference(control, treatment, index)
    lifted = o_log is not None and i_log is not None
    scale_test = replace(test, scale="lift" if lifted else "diff")
    outcome_call = _call(outcome, scale_test)
    index_call = _call(index_row, scale_test) if not isinstance(index_row, Cell) else None
    index_call = index_call or "inconclusive"
    return ArmGap(
        name,
        key.arm,
        control.n,
        treatment.n,
        o_diff.point,
        o_diff.se,
        i_diff.point,
        i_diff.se,
        g_diff.se,
        o_log.point if o_log else None,
        o_log.se if o_log else None,
        i_log.point if i_log else None,
        i_log.se if i_log else None,
        log_gap[1],
        outcome_call,
        index_call,
        None,
    )


def _call(found, test: Test) -> str:
    """The sign of an effect that the test rejects at its level, else inconclusive."""
    if isinstance(found, Cell):
        return "inconclusive"
    known, log, diff, _ = found
    row = compare.unit_row(known, log, diff, test)
    if row.p_value is None or row.p_value >= test.level:
        return "inconclusive"
    return "higher" if (log or diff).point > 0 else "lower"


def _ratio(one: Moments, index: "Index") -> tuple[float | None, float | None]:
    """The log of the outcome's mean over the index's, and its error by the delta method."""
    if one.n < 2:
        return None, None
    y = mean_of(one, 0)
    predicted = index.constant + sum(w * mean_of(one, j + 1) for j, w in enumerate(index.weights))
    if not (y > 0 and predicted > 0):
        return None, None
    weights = [(0, 1 / y), *((j + 1, -w / predicted) for j, w in enumerate(index.weights))]
    u = weighted(one, "u", weights, -index.constant / predicted)
    return math.log(y / predicted), math.sqrt(covariance(u, 0, 0) / one.n)


def _lift_difference(control: Moments, treatment: Moments, index: "Index"):
    """The gap of the lifts between two arms, and its error: the errors of each arm add."""
    lc, sc = _ratio(control, index)
    lt, st = _ratio(treatment, index)
    if None in (lc, lt):
        return None, None
    return lt - lc, math.sqrt(sc * sc + st * st)


def _gap_of(name, key, control, treated, index, arms) -> ExperimentGap:
    from increment.surrogate import unit

    if key is None or control is None or treated is None:
        reason = "no_units"
        return ExperimentGap(
            name, arms, 0 if control is None else control.n, 0, *([None] * 8), reason
        )
    gap = unit.estimates(
        key,
        control,
        treated,
        [(0, 1.0), *((j + 1, -w) for j, w in enumerate(index.weights))],
        -index.constant,
    )
    if isinstance(gap, Cell):
        return ExperimentGap(name, arms, control.n, treated.n, *([None] * 8), gap.reason)
    _, _, diff, _ = gap
    log, log_se = _lift_difference(control, treated, index)
    lc, sc = _ratio(control, index)
    level = None if lc is None else math.exp(lc) - 1
    level_se = None if lc is None else (1 + level) * sc
    return ExperimentGap(
        name,
        arms,
        control.n,
        treated.n,
        diff.point,
        diff.se,
        log,
        log_se,
        level,
        level_se,
        None,
    )
