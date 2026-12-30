"""What the page shows, asked of the package as any user would, and what it could not get."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple, NoReturn

import increment as incr

WHOLE, SEGMENTS, DAYS = "Results", "Effects by segment", "Effects by day"
SHARES = "Arm sizes by day"
SPLIT_DAYS = "Effects by segment and day"
GIVEN = "only results were given, and this needs the data"


class Missing(NamedTuple):
    """A view the page lacks: which, why, and the call or change that brings it."""

    view: str
    why: str
    route: str


@dataclass(frozen=True, slots=True)
class SegmentEffects:
    """The effects by the segments of one column."""

    result: incr.Result
    differences: object = None  # what `incr.heterogeneity.test` says of them; None: it refused

    @property
    def column(self) -> str:
        return self.result.spec.by


@dataclass(slots=True)
class Views:
    """Everything the page draws; a view nobody could give is None or empty, and in `missing`."""

    whole: incr.Result | None = None
    splits: list[SegmentEffects] = field(default_factory=list)
    days: list[incr.Result] = field(default_factory=list)
    split_days: list[incr.Result] = field(default_factory=list)
    checks: object = None  # `incr.health.check`
    shares: object = None  # `incr.health.by_day`
    missing: list[Missing] = field(default_factory=list)
    saved: str | None = None  # when the plan was saved, which a plan without its `by` forgets

    @property
    def results(self) -> list[incr.Result]:
        """Every result, the one without segments and days first."""
        return [
            *filter(None, [self.whole]),
            *(one.result for one in self.splits),
            *self.split_days,
            *self.days,
        ]

    @property
    def metrics(self) -> dict[str, incr.Metric]:
        """Every metric of the results, by name."""
        return {metric.name: metric for one in self.results for metric in one.spec.metrics}

    def ask(self, view: str, call: Callable[[], object]) -> object:
        """What a call gives, or None and a line in `missing` when it is refused."""
        try:
            return call()
        except incr.IncrementError as refused:
            self.lack(view, refused)
        return None

    def lack(self, view: str, refused: incr.IncrementError) -> None:
        """Note a view that was refused."""
        why = refused.reason or incr.explain(refused.code)
        if refused.code == "missing_option":
            why = f"no {refused.field}= was given" + (f" ({why})" if refused.reason else "")
        line = Missing(view, why.rstrip("."), refused.route)
        if line not in self.missing:  # one view asked for each segment is one line
            self.missing.append(line)

    def split(self, result: incr.Result) -> None:
        """Take in a result by segment, and ask whether its segments differ."""
        view = f"Whether effects differ by {result.spec.by}"
        self.splits.append(
            SegmentEffects(result, self.ask(view, lambda: incr.heterogeneity.test(result)))
        )


def of_data(data: object, spec: incr.Spec | None, by: Sequence[str], trend: Sequence[str]) -> Views:
    """Every reading the data allows. The one without segments and days must succeed."""
    spec = spec or incr.Spec()
    columns = dict.fromkeys([*filter(None, [spec.by]), *by])
    plan = spec.replace(by=None, trend=None)
    # How segments are corrected says nothing of rows for all units, where it can be refused.
    by_day = plan.replace(segment_correction=None, segment_fdr=None)
    trends = [spec.trend] if spec.trend else [incr.Spec(trend=one).trend for one in trend]
    source, summed = _read_once(data, by_day, list(columns), trends)
    views = Views(whole=incr.analyze(source, plan), saved=spec.saved)
    for column in columns:
        found = _most(views, f"{SEGMENTS} of {column}", source, plan, by=column)
        if found is not None:
            views.split(found)
    for one in trends:
        held = source if one == summed else data
        found = _most(views, f"{DAYS}, {one}", held, by_day, trend=one)
        if found is not None:
            views.days.append(found)
        elif len(views.missing) > 1 and views.missing[-1][1:] == views.missing[-2][1:]:
            views.missing.pop()  # refused as the trend before it, such as for want of a date
    for one in trends:
        held = source if one == summed else data
        for column in columns:
            found = _most(views, f"{SPLIT_DAYS}, {one}", held, by_day, by=column, trend=one)
            if found is not None:
                views.split_days.append(found)
    views.checks = views.ask("Checks of the data", lambda: incr.health.check(source, plan))
    views.shares = views.ask(SHARES, lambda: incr.health.by_day(data, plan))
    if not columns:
        views.missing.append(Missing(SEGMENTS, "no column was named", "by='<column>'"))
    return views


def of_results(results: Sequence[incr.Result]) -> Views:
    """The views that results alone can give."""
    views, seen, known = Views(), set(), {}
    for result in results:
        spec = result.spec
        reading = (spec.by, spec.trend)
        if reading in seen:
            _refuse("two results are of the same reading", "each reading once, such as one by=")
        seen.add(reading)
        first = results[0].spec
        same = all(known.setdefault(metric.name, metric) == metric for metric in spec.metrics)
        if not same or (spec.arm, spec.control) != (first.arm, first.control):
            reason = "the results do not share their metrics, arms and control"
            _refuse(reason, "the results of one experiment, or a page for each")
        if spec.by and spec.trend:
            views.split_days.append(result)
        elif spec.trend:
            views.days.append(result)
        elif spec.by:
            views.split(result)
        else:
            views.whole = result
    calls = {
        WHOLE: (views.whole, "incr.analyze(data, spec) among the results"),
        SEGMENTS: (views.splits, "incr.analyze(data, spec, by='<column>') among the results"),
        DAYS: (views.days, "incr.analyze(data, spec, trend='cumulative') among the results"),
        SPLIT_DAYS: (
            views.split_days,
            "incr.analyze(data, spec, by='<column>', trend='cumulative') among the results",
        ),
        SHARES: (None, "incr.dashboard.html(data, spec) in place of the results"),
    }
    views.missing += [
        Missing(view, GIVEN, route) for view, (held, route) in calls.items() if not held
    ]
    return views


def _read_once(
    data: object, plan: incr.Spec, by: list[str], trends: list[str]
) -> tuple[object, str | None]:
    """What a warehouse holds, summed in one query so that its views are of one moment.

    One query sums the days of one trend, the first if it can; that one is given beside the sums.
    What cannot be summed, such as a quantile, is read again for each view.
    """
    if _logged(data) or type(data).__module__.partition(".")[0] == "ibis":
        for trend in dict.fromkeys([*trends[:1], None]):
            try:
                return incr.summarize(data, plan, by=by or None, trend=trend), trend
            except incr.IncrementError:
                continue  # the reading itself says what is wrong, if anything is
    return data, None


def _most(views: Views, view: str, data: object, plan: incr.Spec, **reading: str) -> object:
    """The rows by segment or by day, of the metrics that have any: a quantile has none."""
    declared = views.whole.spec.metrics

    def ask(metrics: Sequence[incr.Metric]) -> incr.Result:
        return incr.analyze(data, plan.replace(metrics=metrics, **reading))

    try:
        return ask(declared)
    except incr.IncrementError as refused:
        first = refused
    kept, lost = [], []
    for metric in declared if len(declared) > 1 else ():
        try:
            ask([metric])
            kept.append(metric)
        except incr.IncrementError as refused:
            lost.append((metric, refused))
    if not kept:  # for a reason most of them share, such as a table without days
        codes = Counter(refused.code for _, refused in lost)
        most = [refused for _, refused in lost if codes[refused.code] == max(codes.values())]
        views.lack(view, most[0] if most else first)
        return None
    for metric, refused in lost:
        views.lack(f"{view}: {metric.name}", refused)
    return views.ask(view, lambda: ask(kept))


def _logged(data: object) -> bool:
    """Whether the data is an `incr.Exposures`; asking its class would load the warehouse."""
    return getattr(data, "kind", None) == "exposures"


def check_parts(parts: Sequence[str], views: Views) -> None:
    """Refuse a part that was named and would be empty, with the way to fill it."""
    held = {
        "results": (views.whole, WHOLE),
        "segments": (views.splits, SEGMENTS),
        "days": (views.days, DAYS),
    }
    for part, (found, view) in held.items():
        if part in parts and not found:
            route = "trend='cumulative', or parts=<without 'days'>"
            unasked = Missing(view, "no trend is asked for", route)
            lack = next((one for one in views.missing if one.view.startswith(view)), unasked)
            _refuse(f"{part!r} has nothing to show: {lack.why}", lack.route, "parts", value=part)


def check_symbols(symbols: Mapping[str, str] | None, views: Views) -> dict[str, str]:
    """The symbols by metric, each of a metric the page shows."""
    names = list(views.metrics)
    for name, symbol in (symbols or {}).items():
        if name not in names or not isinstance(symbol, str) or not symbol.strip():
            route = f"symbols={{{names[0]!r}: '$'}}"
            reason = "it maps a metric's name to what its numbers are in"
            _refuse(reason, route, field="symbols", value=str(name), allowed=tuple(names))
    return dict(symbols or {})


def refuse_empty(views: Views) -> NoReturn:
    """Refuse a page on which nothing would stand, with the way to fill it."""
    lack = next(iter(views.missing), Missing(DAYS, "nothing was asked for", "by='<column>'"))
    _refuse(f"the parts named have nothing to show: {lack.why}", lack.route, "parts")


def _refuse(reason: str, route: str, field: str = "data", **about: object) -> NoReturn:
    about = {"value": None} | about
    raise incr.InvalidArgument("invalid_option", field=field, route=route, reason=reason, **about)
