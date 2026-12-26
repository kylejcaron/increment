"""The plan: which test each cell gets, what is selected together, and the one decision.

It alone sets levels (`cells.Test` says what one means), and it never sees data. Section numbers are those of
pilot/features/decisions/method.md.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction

from incr import _units
from incr.cells import NEVER_MEMBER, NEVER_SELECTED, REASONS, Cell, Decision, Key, Row, Test
from incr.errors import refuse
from incr.metrics import Metric, written
from incr.numerics import down, p_value
from incr.sample_ratio import SampleRatio
from incr.spec import GOOD, Spec

EXACT = frozenset({"exact", "score"})  # the methods of a row whose test is the finite-sample one


# Levels and sides (§2.3, §3.1, §3.2)


def first_test(metric: Metric, spec: Spec, arms: int = 1, cells: int = 1) -> Test:
    """The test of a metric in one treatment arm, before anything is selected.

    Primaries share the level among themselves and over `arms`, the treatment arms with units;
    `cells` is what a Bonferroni correction over segments divides any level by.
    """
    # Days and looks by segment keep the roles' own levels.
    by_segment = spec.by is not None and spec.trend is None and spec.sequential is None
    if metric.role == "primary" and not by_segment:
        cells *= arms * sum(one.role == "primary" for one in spec.metrics)
    level = _part("alpha", spec.alpha, 1, cells)
    if by_segment:
        together = spec.segment_rule[0] == "fdr"
    else:
        together = metric.role == "secondary" and spec.trend is None
    use = "member" if together else "alone"
    if by_segment and spec.design.kind == "encouragement":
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
    if spec.trend is not None:
        return []
    members = [cell for cell in cells if cell.family == "member"]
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


def _compared(spec: Spec, metric: Metric, row: Row, test: Test) -> float | None:
    """The p-value a member is selected by; None when it is surely not selected."""
    if row.p_value is not None:
        return row.p_value
    # Over clusters a margin in the metric's units is selected by a p-value that its row, as today,
    # does not show; without an error there is none, whatever else the reason would allow (§3.3).
    hidden = test.scale == "diff" and row.clusters is not None
    if hidden and row.diff.se:
        return p_value((row.diff.point - test.null) / row.diff.se, row.diff.df, test.side)
    if spec.by is None and (hidden or row.reason not in NEVER_SELECTED):
        reason = f"it is selected with others and has no p-value: {REASONS.get(row.reason)}"
        route = f"{written(metric)} without role= or metrics=<the list without it>"
        value = metric.name
        refuse("incomplete_family", field="metrics", value=value, route=route, reason=reason)
    return None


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
    rows = {cell.key: cell.cut(tests[cell.key]) for cell in cells}
    followers = defaultdict(list)
    for cell in cells:
        if cell.family == "follows":
            followers[_leader(cell)].append(cell)
    lost = set()  # members, and what follows them, that were not selected
    for family, rate, field in _families(spec, metrics, cells):
        p_values = [
            _compared(spec, metrics[cell.key.metric], rows[cell.key], tests[cell.key])
            for cell in family
        ]
        chosen, cut = select(p_values, rate, field)
        numbers = {"family_size": len(family), "family_threshold": cut}
        for cell, won in zip(family, chosen, strict=True):
            both = [cell, *followers[cell.key]]
            for one in both if won else ():
                test = replace(tests[one.key], level=min(cut, spec.alpha), use="selected")
                rows[one.key], tests[one.key] = _cut_again(one, rows[one.key], test), test
            lost.update(one.key for one in both if not won)
            row = rows[cell.key]
            # Today a secondary with no estimate counts, and its row does not say so (defect 5).
            if spec.by is not None or row.lift or row.diff:
                rows[cell.key] = replace(row, selected=won, extra={**row.extra, **numbers})
    done = []
    for cell in cells:
        # A cell apart is about the arm, or a statistic of your own: no role, no good side.
        metric = None if cell.family == "apart" else metrics[cell.key.metric]
        row, test = rows[cell.key], tests[cell.key]
        if metric is not None and metric.prior is not None:
            # Once per row, under the test it is finally shown at.
            columns = _units.require(metric.prior.kind, "add")(row, metric, test)
            row = replace(row, extra={**row.extra, **columns})
        done.append(finished(spec, metric, row, test, lost=cell.key in lost))
    return done


def finished(spec: Spec, metric: Metric | None, row: Row, test: Test, *, lost: bool) -> Row:
    """The row with the plan's own fields: role, side, finding, and why it is not selected.

    `metric` is None for a row that is about none; `lost`: it was up for selection and not selected.
    """
    better = metric and metric.better
    if spec.trend is not None:
        finding = "monitoring"
    elif row.own:
        finding = "reported"  # as today, nothing is concluded from it, whatever its p-value
    elif row.rejected is None:
        finding = "unavailable"
    elif not row.rejected or row.direction is None or lost:
        finding = "inconclusive"
    elif test.null:
        finding = "no_worse" if row.direction == better else "inconclusive"
    elif better is None:
        finding = row.direction
    else:
        finding = "better" if row.direction == better else "worse"
    # A statistic of your own chose its test itself.
    side = None if row.scale == "own" else test.side
    # Its own interval says otherwise, so the row must say why it is inconclusive.
    reason = row.reason or ("not_selected" if lost and row.rejected else None)
    role = metric and metric.role
    return replace(row, role=role, alternative=side, finding=finding, reason=reason)


# The decision (§4.3)


def decide(spec: Spec, rows: Sequence[Row], sizes: SampleRatio) -> Decision:
    """The verdict of finished rows: the first line that holds, in any treatment arm."""
    metrics = {metric.name: metric for metric in spec.metrics}
    arms = _arm_reasons(sizes)
    if spec.by is not None or spec.trend is not None:
        return _decision("not_evaluated", arms | {"incomplete_scope"})
    faults = {
        _primary_fault(row, metrics[row.key.metric].better or GOOD.get(spec.alternative))
        for row in rows
        if row.role == "primary"
    }
    if not faults or "primary_unavailable" in faults:
        return _decision("not_evaluated", arms | {"primary_unavailable"})
    faults.discard(None)
    if blocking := faults - {"direction_unspecified"}:
        return _decision("block", arms | blocking)
    if faults:
        return _decision("not_evaluated", arms | faults)
    # A guardrail's margin is about the effect of assignment, so one on takers does not count (§4.3).
    guards = [row for row in rows if row.role == "guardrail" and row.key.estimand != "late"]
    if any(row.rejected is None for row in guards):
        return _decision("not_evaluated", arms | {"guardrail_unavailable"})
    if any(not row.rejected or row.direction != metrics[row.key.metric].better for row in guards):
        return _decision("block", arms | {"guardrail_inconclusive"})
    if "allocation_mismatch" in arms:
        return _decision("block", arms)
    return _decision("not_evaluated" if arms else "pass", arms)  # unchecked is not broken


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
    declared = sizes.reason != "allocation_not_declared"
    return {"allocation_not_checked" if declared else "allocation_not_declared"}
