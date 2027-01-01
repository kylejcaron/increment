"""The plan: which test each cell gets, what is selected together, and the one decision.

It alone sets levels (`cells.Test` says what one means), and it never sees data. Section numbers are those of
docs/development/methods/decisions.md.
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING

from increment import _units
from increment.cells import (
    NEVER_MEMBER,
    NEVER_SELECTED,
    REASONS,
    Cell,
    Decision,
    Effect,
    Key,
    Row,
    Test,
    Verdict,
    tipping_gap,
)
from increment.errors import refuse, removed
from increment.metrics import Metric, written
from increment.numerics import down, p_value
from increment.sample_ratio import SampleRatio
from increment.spec import GOOD, Spec

FAMILY = ("family_size", "family_threshold")  # what a row says of the rows it was judged with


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
    level = min(_part("fdr", spec.fdr, 1, members), spec.alpha)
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
    # A long-term row without a role concludes nothing, so it takes no rejections from the others.
    declared, others, long_term = [], [], []
    for cell in members:
        if cell.reason not in NEVER_MEMBER:
            metric = metrics[cell.key.metric]
            apart = others if metric.index is None else long_term
            (apart if metric.role is None else declared).append(cell)
    return [(family, rate, "segment_fdr") for family in (declared, others, long_term)]


def _compared(spec: Spec, metric: Metric, row: Row, test: Test) -> float | None:
    """The p-value a member is selected by; None when it is surely not selected."""
    if row.p_value is not None:
        return row.p_value
    # Over clusters a margin in the metric's units is selected by a p-value that its row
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


def _selected(test: Test, cut: float, alpha: float) -> Test:
    """The test a selected member is cut again at."""
    return replace(test, level=min(cut, alpha), use="selected")


def _cut_selected(
    family: Sequence[Cell],
    chosen: Sequence[bool],
    tests: Mapping[Key, Test],
    cut: float,
    alpha: float,
) -> dict[int, Row]:
    """The rows of the selected members at the level they are selected at, by place in the family."""
    return {
        at: cell.cut(_selected(tests[cell.key], cut, alpha))
        for at, (cell, won) in enumerate(zip(family, chosen, strict=True))
        if won
    }


def _keeping_errors(row: Row, first: Row) -> Row:
    """`row`, which the selection's level left without errors, with those of its first cut: the
    segments are compared by them, whatever the selection withholds. Its points stay, and no ends.
    """

    def with_error(now: Effect | None, then: Effect | None) -> Effect | None:
        if now is None or then is None:
            return now
        return replace(now, se=then.se, df=then.df)

    lift, diff = with_error(row.lift, first.lift), with_error(row.diff, first.diff)
    return replace(row, lift=lift, diff=diff)


def _cut_again(row: Row, first: Row) -> Row:
    """The selected cell's row. Its p-value stays the one it was selected by, unless the exact test
    gives this row, whose p-value belongs to its own interval (§3.3). A row this level leaves without
    an effect, as it can a quantile's, has none.
    """
    if row.method == "exact" or not (row.lift or row.diff):
        return row
    return replace(row, p_value=first.p_value, method=first.method)


def beyond_margin(
    cut: Callable[[Test], Row], row: Row, test: Test, level: float
) -> tuple[Row, Test]:
    """The row and its test, turned round when the metric is shown to lose more than its margin.

    A test against a margin asks only for "no worse". Each end of its interval is a bound of its own,
    so the far one is tested, too, at `level`; if it lies beyond the margin the row is of that test.
    """
    if not test.null or row.rejected or row.rejected is None:
        return row, test
    found = row.lift if test.scale == "lift" else row.diff
    if found and found.point is not None and (found.point < test.null) == (test.side == "less"):
        return row, test  # the estimate itself is within the margin
    other = replace(test, side="less" if test.side == "greater" else "greater", level=level)
    other = replace(other, use="alone")
    turned = cut(other)
    if not turned.rejected or turned.direction is None:
        return row, test
    family = {name: row.extra[name] for name in FAMILY if name in row.extra}
    return replace(turned, selected=row.selected, extra={**turned.extra, **family}), other


def settle(spec: Spec, cells: Sequence[Cell]) -> list[Row]:
    """Every cell's finished row, in the order given: cut, selected, the selected cut again."""
    metrics = {metric.name: metric for metric in spec.metrics}
    tests = _first_tests(spec, metrics, cells)
    rows = {cell.key: cell.cut(tests[cell.key]) for cell in cells}
    followers = defaultdict(list)
    for cell in cells:
        if cell.family == "follows":
            followers[_leader(cell)].append(cell)
    # Members, and what follows them, that were not selected; a loss beyond a margin is then claimed
    # at the level of the first to be selected, so that all the family's claims keep to its rate.
    lost = {}
    for family, rate, field in _families(spec, metrics, cells):
        p_values = [
            _compared(spec, metrics[cell.key.metric], rows[cell.key], tests[cell.key])
            for cell in family
        ]
        chosen, cut = select(p_values, rate, field)
        # A member is judged at the level its p-value is compared at: one whose denominator is
        # too weak there leaves the selection, which is made again without it.
        while True:
            again = _cut_selected(family, chosen, tests, cut, spec.alpha)
            weak = {at: row for at, row in again.items() if row.reason == "weak_denominator"}
            if not weak:
                break
            for at, row in weak.items():
                key = family[at].key
                p_values[at], rows[key] = None, _keeping_errors(row, rows[key])
            chosen, cut = select(p_values, rate, field)
        numbers = dict(zip(FAMILY, (len(family), cut), strict=True))
        for at, (cell, won) in enumerate(zip(family, chosen, strict=True)):
            both = [cell, *followers[cell.key]]
            for one in both if won else ():
                test = _selected(tests[one.key], cut, spec.alpha)
                row = again[at] if one is cell else one.cut(test)
                rows[one.key], tests[one.key] = _cut_again(row, rows[one.key]), test
            if not won:
                level = min(spec.alpha, down(Fraction(rate) / len(family)))
                lost |= dict.fromkeys((one.key for one in both), level)
            row = rows[cell.key]
            # Today a secondary with no estimate counts, and its row does not say so (defect 5).
            if spec.by is not None or row.lift or row.diff:
                rows[cell.key] = replace(row, selected=won, extra={**row.extra, **numbers})
    done = []
    for cell in cells:
        # A cell apart is about the arm, or a statistic of your own: no role, no good side.
        metric = None if cell.family == "apart" else metrics[cell.key.metric]
        row, test, out = rows[cell.key], tests[cell.key], cell.key in lost
        if spec.trend is None:
            row, last = beyond_margin(cell.cut, row, test, lost.get(cell.key, test.level))
            test, out = last, out and last is test
        if metric is not None and metric.prior is not None:
            # Once per row, under the test it is finally shown at.
            columns = _units.require(metric.prior.kind, "add")(row, metric, test)
            row = replace(row, extra={**row.extra, **columns})
        done.append(finished(spec, metric, row, test, lost=out))
    return done


def finished(spec: Spec, metric: Metric | None, row: Row, test: Test, *, lost: bool) -> Row:
    """The row with the plan's own fields: role, side, finding, and why it is not selected.

    `metric` is None for a row that is about none; `lost`: it was up for selection and not selected.
    """
    better, role = metric and metric.better, metric and metric.role
    if spec.trend is not None:
        finding = "monitoring"
    elif row.rejected is None and not row.own:
        finding = "unavailable"
    elif row.own or (metric and metric.index and role is None):
        finding = "reported"  # nothing is concluded from it, whatever its p-value
    elif not row.rejected or row.direction is None or lost:
        finding = "inconclusive"
    elif test.null:
        finding = "no_worse" if row.direction == better else "worse"
    elif better is None:
        finding = row.direction
    else:
        finding = "better" if row.direction == better else "worse"
    # A statistic of your own chose its test itself.
    side = None if row.scale == "own" else test.side
    # Its own interval says otherwise, so the row must say why it is inconclusive.
    reason = row.reason or ("not_selected" if lost and row.rejected else None)
    extra = row.extra
    if metric and metric.index:
        extra = {**row.extra, "tipping_gap": tipping_gap(row, test)}
    return replace(row, role=role, alternative=side, finding=finding, reason=reason, extra=extra)


# The decision (§4.3)


# The verdict is that of the first line with a code that was found, and names that line's codes.
LINES = (
    ("not_evaluated", {"incomplete_scope", "split_scope"}),
    ("not_evaluated", {"primary_unavailable"}),
    (
        "block",
        {"primary_inconclusive", "primary_worse", "direction_not_established", "guardrail_worse"},
    ),
    ("not_evaluated", {"direction_unspecified"}),
    ("not_evaluated", {"guardrail_unavailable"}),
    ("block", {"guardrail_inconclusive", "allocation_mismatch", "trigger_mismatch"}),
    ("not_evaluated", {"allocation_not_checked", "allocation_not_declared"}),
)
# These are named whatever the line.
ALWAYS = {
    *("guardrail_worse", "allocation_mismatch", "trigger_mismatch"),
    *("allocation_not_checked", "allocation_not_declared"),
}


def decide(spec: Spec, rows: Sequence[Row], sizes: SampleRatio) -> Decision:
    """The verdict of finished rows over every treatment arm, and of each arm by its own rows.

    The primaries' chance of a false alarm holds over all arms together, a guardrail's in each arm:
    of k arms at their margin, one or more passes its guardrail in up to k times `alpha` of cases.
    The whole verdict needs every arm, and so has no such surplus.
    """
    sized = dict.fromkeys(_arm_reasons(sizes), ())
    if spec.by is not None or spec.trend is not None:
        whole, arms = _verdict({"split_scope": (), **sized}), {}
    else:
        by_arm = defaultdict(list)
        for row in rows:
            if row.role in ("primary", "guardrail"):
                by_arm[row.key.arm].append(row)
        whole = _verdict(_faults(spec, rows) | sized)
        arms = {arm: _verdict(_faults(spec, own) | sized) for arm, own in by_arm.items()}
    return Decision(whole.verdict, whole.reasons, whole.metrics, arms)


def _verdict(found: Mapping[str, tuple[str, ...]]) -> Verdict:
    """The verdict of what was found: codes, each with the metrics it is about, if any."""
    verdict, line = next(
        ((word, line) for word, line in LINES if line & found.keys()), ("pass", ())
    )
    named = tuple(sorted(code for code in found if code in line or code in ALWAYS))
    return Verdict(verdict, named, {code: found[code] for code in named if found[code]})


def _faults(spec: Spec, rows: Iterable[Row]) -> dict[str, tuple[str, ...]]:
    """What keeps the primaries and the guardrails from passing, with the metrics it is true of."""
    metrics = {metric.name: metric for metric in spec.metrics}
    found, declared = defaultdict(dict), False
    for row in rows:
        fault, name = None, row.key.metric
        declared = declared or row.role == "primary"
        if name is None or not _decides(row, metrics[name]):
            continue
        if row.role == "primary":
            fault = _primary_fault(row, metrics[name].better or GOOD.get(spec.alternative))
        elif row.role == "guardrail":
            fault = _guardrail_fault(row, metrics[name].better)
        if fault:
            found[fault][name] = None
    faults = {fault: tuple(names) for fault, names in found.items()}
    return faults if declared else faults | {"primary_unavailable": ()}


def _decides(row: Row, metric: Metric) -> bool:
    """Whether a row counts for its metric's role. A margin is about the effect of assignment, so
    beside one the effect on takers, which is tested for a change, does not (§4.3).
    """
    margin = metric.margin_lift is not None or metric.margin_diff is not None
    return not (margin and row.key.estimand == "late")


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


def _guardrail_fault(row: Row, good: str) -> str | None:
    """What keeps a guardrail's row from passing; None when nothing does."""
    if row.rejected is None:
        return "guardrail_unavailable"
    if not row.rejected or row.direction is None:
        return "guardrail_inconclusive"
    return None if row.direction == good else "guardrail_worse"


def _arm_reasons(sizes: SampleRatio) -> set[str]:
    """The arm-size code, listed whatever the verdict."""
    if sizes.finding == "consistent":
        return set()
    if sizes.finding == "mismatch":
        return {"trigger_mismatch" if sizes.reason == "triggered" else "allocation_mismatch"}
    declared = sizes.reason != "allocation_not_declared"
    return {"allocation_not_checked" if declared else "allocation_not_declared"}


if not TYPE_CHECKING:
    __getattr__ = removed(__name__)
