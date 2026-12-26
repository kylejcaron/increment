"""The plan: which test each cell gets, what is selected together, and the one decision.

It alone knows about levels, and it never sees data. Section numbers are those of
pilot/features/decisions/method.md.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction

from incr.cells import NEVER_MEMBER, NEVER_SELECTED, REASONS, Cell, Key, Row, Test
from incr.errors import refuse
from incr.metrics import Metric, written
from incr.numerics import down, p_value
from incr.sample_ratio import UNDECLARED, SampleRatio
from incr.spec import GOOD, Spec

EXACT = frozenset({"exact", "score"})  # the methods of a row whose test is the finite-sample one

# The codes behind a verdict: the words of `Decision.reasons`.
DECISION_REASONS = {
    "incomplete_scope": "rows by segment or by day are for reading; the call without them decides",
    "primary_unavailable": "no primary is declared, or a primary's row has no test",
    "primary_inconclusive": "a primary is not shown to differ, or to stay within its margin",
    "primary_worse": "a primary moved the wrong way",
    "direction_not_established": "a primary differs, and which way is not settled",
    "direction_unspecified": "a two-sided primary differs, and does not say which way is better",
    "guardrail_unavailable": "a guardrail's row has no test",
    "guardrail_inconclusive": "a guardrail is not shown to stay within its margin",
    "allocation_mismatch": "the arm sizes do not fit the planned shares",
    "allocation_not_declared": "the arm sizes need allocation= and scheme='independent'",
    "allocation_not_checked": "the arm sizes cannot be checked with this design or source",
}


@dataclass(frozen=True, slots=True)
class Decision:
    """The experiment's verdict, and the codes behind it."""

    verdict: str  # "pass", "block" or "not_evaluated"
    reasons: tuple[str, ...] = ()  # words of DECISION_REASONS, in alphabetical order


# Levels and sides (§2.3, §3.1, §3.2)


def first_test(metric: Metric, spec: Spec, arms: int = 1, cells: int = 1) -> Test:
    """The test of a metric in one treatment arm, before anything is selected.

    Primaries share the level among themselves and over `arms`, the treatment arms with units;
    `cells` is what a Bonferroni correction over segments divides any level by.
    """
    whole_level = _by_segment(spec)
    if metric.role == "primary" and not whole_level:
        cells *= arms * sum(one.role == "primary" for one in spec.metrics)
    level = _part("alpha", spec.alpha, 1, cells)
    if whole_level:
        together = spec.segment_rule[0] == "fdr"
    else:
        together = metric.role == "secondary" and spec.trend is None
    use = "member" if together else "alone"
    if whole_level and spec.design.kind == "encouragement":
        return Test(level, use=use)  # today neither sides nor margins there (encouragement §2.5)
    scale = "diff" if metric.margin_lift is None else "lift"
    margin = metric.margin_diff if metric.margin_lift is None else metric.margin_lift
    if margin is None:
        return Test(level, spec.alternative, use=use)
    # A margin asks for "not worse than this", on the good side whatever the call's (§2.3).
    if metric.better == "higher":
        return Test(level, "greater", -margin, scale, use)
    return Test(level, "less", margin, scale, use)


def planned_test(metric: Metric, spec: Spec, arms: int = 1) -> Test:
    """The test a metric is sized for, before there is data: `first_test`, but for a secondary.

    That one is sized to be selected even if it is the only one to be (planning §4.1), a level at
    which no row is cut first.
    """
    test = first_test(metric, spec, arms)
    if metric.role != "secondary":
        return test
    members = arms * sum(one.role == "secondary" for one in spec.metrics)
    level = _part("fdr", spec.fdr, 1, members)
    if spec.sequential is not None:
        level = min(level, spec.alpha)
    return replace(test, level=level, use="alone")


def _by_segment(spec: Spec) -> bool:
    """Whether rows are split by segment alone; days and looks keep the roles' own levels."""
    return spec.by is not None and spec.trend is None and spec.sequential is None


def _part(field: str, level: float, times: int, over: int) -> float:
    """The largest float not above level * times / over, refused when that is zero."""
    found = down(Fraction(level) * times / over)
    if not found:
        reason = f"divided over {over} tests it is below the smallest number"
        route = f"{field}=<a larger level>"
        refuse("out_of_range", field=field, value=level, route=route, reason=reason)
    return found


def _first_tests(spec: Spec, metrics: Mapping[str, Metric], cells: Sequence[Cell]) -> dict:
    """The first test of every cell, by key."""
    tests: dict[Key, Test] = {}
    own = defaultdict(list)
    for cell in cells:
        if cell.family == "member":
            own[cell.key.metric].append(cell)
        elif cell.family == "apart":
            tests[cell.key] = Test(spec.alpha)
    for name, members in own.items():
        parts = max(_bonferroni_parts(spec, members), 1)
        # An arm counts where it has units, though none of them has a value of the metric.
        arms = Counter(_place(cell.key) for cell in members if cell.reason != "no_units")
        for cell in members:
            seen = max(arms[_place(cell.key)], 1)
            tests[cell.key] = first_test(metrics[name], spec, seen, parts)
    for cell in cells:
        if cell.family == "follows":
            tests[cell.key] = replace(tests[_leader(cell)], null=0.0, scale="lift")
    return tests


def _bonferroni_parts(spec: Spec, members: Sequence[Cell]) -> int:
    """How many tests of one metric share each level over segments (§3.2, segments §4.1)."""
    if spec.by is None or spec.segment_rule[0] != "bonferroni":
        return 1
    if spec.trend is not None:
        return len({cell.key.segment for cell in members})
    return sum(cell.reason not in NEVER_MEMBER for cell in members)


def _place(key: Key) -> tuple:
    return key.segment, key.date


def _leader(cell: Cell) -> Key:
    return cell.key._replace(estimand=cell.leader)


# Selection (§3.3, §3.4)


def select(
    p_values: Sequence[float | None], rate: float, field: str = "fdr"
) -> tuple[list[bool], float | None]:
    """Benjamini and Hochberg's step up: which are selected, and the largest p-value that would be.

    A p-value of None counts and is never selected. `field` is the option that set the rate.
    """
    known = sorted(p for p in p_values if p is not None)
    for k in range(len(known), 0, -1):
        cut = _part(field, rate, k, len(p_values))
        if known[k - 1] <= cut:
            return [p is not None and p <= cut for p in p_values], cut
    return [False] * len(p_values), None


def _families(
    spec: Spec, metrics: Mapping[str, Metric], cells: Iterable[Cell]
) -> list[tuple[list[Cell], float, str]]:
    """The cells selected together, with the rate and the option that set it."""
    members = [cell for cell in cells if cell.family == "member"]
    if spec.trend is not None:
        return []
    if spec.by is None:
        seconds = [cell for cell in members if metrics[cell.key.metric].role == "secondary"]
        return [([cell for cell in seconds if cell.reason != "no_units"], spec.fdr, "fdr")]
    correction, rate = spec.segment_rule
    if correction != "fdr":
        return []
    # Counts alone leave a cell out; a metric with no role is never selected beside a declared one.
    declared, others = [], []
    for cell in members:
        if cell.reason not in NEVER_MEMBER:
            (others if metrics[cell.key.metric].role is None else declared).append(cell)
    return [(declared, rate, "segment_fdr"), (others, rate, "segment_fdr")]


def _compared(row: Row, metric: Metric, test: Test, *, by_segment: bool) -> float | None:
    """The p-value a member is selected by; None when it is surely not selected."""
    if row.p_value is not None:
        return row.p_value
    # Over clusters a margin in the metric's units is selected by a p-value that its row, as today,
    # does not show; without an error there is none, whatever else the reason would allow (§3.3).
    hidden = test.scale == "diff" and row.clusters is not None
    if hidden and row.diff.se:
        return p_value((row.diff.point - test.null) / row.diff.se, row.diff.df, test.side)
    if not by_segment and (hidden or row.reason not in NEVER_SELECTED):
        reason = f"it is selected with others and has no p-value: {REASONS.get(row.reason)}"
        route = f"{written(metric)} without role= or metrics=<the list without it>"
        value = metric.name
        refuse("incomplete_family", field="metrics", value=value, route=route, reason=reason)
    return None


def _first_cut(spec: Spec, cell: Cell, test: Test) -> Row:
    """The cell's row under its first test."""
    row = cell.cut(test)
    # Today a segment where an arm's mean is not positive shows no number, not even the difference,
    # and is never selected (segments §3.1 and defect 6); an encouragement has no such gate.
    gated = _by_segment(spec) and spec.design.kind != "encouragement" and test.scale == "lift"
    if gated and row.reason == "nonpositive_mean" and row.method not in EXACT:
        return Row(key=row.key, method=row.method, scale=row.scale, reason=row.reason)
    return row


def _cut_again(cell: Cell, first: Row, test: Test) -> Row:
    """The selected cell's row. Its p-value stays the one it was selected by, unless the exact test
    gives this row, whose p-value belongs to its own interval (§3.3). A row this level leaves without
    an effect, as it can a quantile's, has none.
    """
    row = cell.cut(test)
    if row.method in EXACT or not (row.lift or row.diff):
        return row
    return replace(row, p_value=first.p_value, method=first.method)


def settle(spec: Spec, cells: Sequence[Cell]) -> list[Row]:
    """Every cell's finished row, in the order given: cut, selected, the selected cut again."""
    metrics = {metric.name: metric for metric in spec.metrics}
    tests = _first_tests(spec, metrics, cells)
    rows = {cell.key: _first_cut(spec, cell, tests[cell.key]) for cell in cells}
    followers = defaultdict(list)
    for cell in cells:
        if cell.family == "follows":
            followers[_leader(cell)].append(cell)
    lost = set()  # members, and what follows them, that were not selected
    for family, rate, field in _families(spec, metrics, cells):
        by_segment = spec.by is not None
        p_values = [
            _compared(
                rows[cell.key], metrics[cell.key.metric], tests[cell.key], by_segment=by_segment
            )
            for cell in family
        ]
        chosen, cut = select(p_values, rate, field)
        numbers = {"family_size": len(family), "family_threshold": cut}
        for cell, won in zip(family, chosen, strict=True):
            both = [cell, *followers[cell.key]]
            for one in both if won else ():
                again = replace(tests[one.key], level=min(cut, spec.alpha), use="selected")
                rows[one.key] = _cut_again(one, rows[one.key], again)
            lost.update(one.key for one in both if not won)
            row = rows[cell.key]
            # Today a secondary with no estimate counts, and its row does not say so (defect 5).
            if by_segment or row.lift or row.diff:
                rows[cell.key] = replace(row, selected=won, extra={**row.extra, **numbers})
    return [
        _finished(spec, metrics.get(cell.key.metric), cell, rows[cell.key], tests[cell.key], lost)
        for cell in cells
    ]


def _finished(
    spec: Spec, metric: Metric | None, cell: Cell, row: Row, test: Test, lost: set[Key]
) -> Row:
    """The row with the plan's own fields."""
    if cell.family == "apart":
        metric = None  # it is about the arm, or a statistic of your own: no role, no good side
    better = metric and metric.better
    if spec.trend is not None:
        finding = "monitoring"
    elif row.rejected is None:
        finding = "unavailable"
    elif not row.rejected or row.direction is None or cell.key in lost:
        finding = "inconclusive"
    elif test.null:
        finding = "no_worse" if row.direction == better else "inconclusive"
    elif better is None:
        finding = row.direction
    else:
        finding = "better" if row.direction == better else "worse"
    return replace(row, role=metric and metric.role, alternative=test.side, finding=finding)


# The decision (§4.3)


def decide(spec: Spec, rows: Iterable[Row], sizes: SampleRatio) -> Decision:
    """The verdict of finished rows: the first line that holds, in any treatment arm."""
    metrics = {metric.name: metric for metric in spec.metrics}
    arms = _arm_reasons(sizes)
    if spec.by is not None or spec.trend is not None:
        return _decision("not_evaluated", arms | {"incomplete_scope"})
    rows = list(rows)
    primaries = {
        _primary_fault(row, metrics[row.key.metric].better or GOOD.get(spec.alternative))
        for row in rows
        if row.role == "primary"
    }
    if not primaries or "primary_unavailable" in primaries:
        return _decision("not_evaluated", arms | {"primary_unavailable"})
    faults = primaries - {None}
    if faults - {"direction_unspecified"}:
        return _decision("block", arms | faults - {"direction_unspecified"})
    if faults:
        return _decision("not_evaluated", arms | faults)
    # A guardrail's margin is about the effect of assignment, so one on takers does not count (§4.3).
    guards = [row for row in rows if row.role == "guardrail" and row.key.estimand != "late"]
    if any(row.rejected is None for row in guards):
        return _decision("not_evaluated", arms | {"guardrail_unavailable"})
    if any(not row.rejected or row.direction != metrics[row.key.metric].better for row in guards):
        return _decision("block", arms | {"guardrail_inconclusive"})
    return _decision("block" if arms else "pass", arms)


def _decision(verdict: str, reasons: set[str]) -> Decision:
    return Decision(verdict, tuple(sorted(reasons)))


def _primary_fault(row: Row, good: str | None) -> str | None:
    """What keeps a primary's row from passing; None when nothing does."""
    if row.rejected is None:
        return "primary_unavailable"
    if not row.rejected:
        return "primary_inconclusive"
    if good is None:
        return "direction_unspecified"
    if row.direction is None:
        return "direction_not_established"
    return None if row.direction == good else "primary_worse"


def _arm_reasons(sizes: SampleRatio) -> set[str]:
    """The arm-size code, listed whatever the verdict."""
    if sizes.finding == "consistent":
        return set()
    if sizes.finding == "mismatch":
        return {"allocation_mismatch"}
    declarable = sizes.reason in UNDECLARED
    return {"allocation_not_declared" if declarable else "allocation_not_checked"}
