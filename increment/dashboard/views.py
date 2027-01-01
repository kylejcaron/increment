"""What the page shows, asked of the package as any user would, and what it could not get."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple, NoReturn

import increment as incr

WHOLE, SEGMENTS, DAYS = "Results", "Effects by segment", "Effects by day"
SHARES = "Arm sizes by day"
SPLIT_DAYS = "Effects by segment and day"
TREND = ("cumulative", "daily", "completed")  # the days shown unless some are named
GIVEN = "only results were given, and this needs the data"


class Missing(NamedTuple):
    """A view the page lacks: which, why, and the call or change that brings it."""

    views: tuple[str, ...]  # every view this why and route refuse, each named once
    why: str
    route: str


@dataclass(frozen=True, slots=True)
class SegmentEffects:
    """The effects by the segments of one column."""

    result: incr.Result
    differences: Any = None  # what `incr.heterogeneity.test` says of them; None: it refused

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
        line = Missing((view,), why.rstrip("."), refused.route)
        # Views refused for one reason and route share a line, which names each once.
        for n, known in enumerate(self.missing):
            if (known.why, known.route) == (line.why, line.route):
                if view not in known.views:
                    self.missing[n] = known._replace(views=(*known.views, view))
                return
        self.missing.append(line)

    def forget(self, view: str) -> None:
        """Take back that a view was refused, whole or for some metrics."""
        for at, one in enumerate(self.missing):
            kept = tuple(v for v in one.views if v.partition(":")[0] != view)
            self.missing[at] = one._replace(views=kept)
        self.missing = [one for one in self.missing if one.views]

    def split(self, result: incr.Result) -> None:
        """Take in a result by segment, and ask whether its segments differ."""
        view = f"Whether effects differ by {result.spec.by}"
        self.splits.append(
            SegmentEffects(result, self.ask(view, lambda: incr.heterogeneity.test(result)))
        )


def of_data(
    data: object,
    spec: incr.Spec | None,
    by: Sequence[str],
    trend: Sequence[str] | None,
    *,
    explore: bool = True,
) -> Views:
    """Every reading the data allows. The one without segments and days must succeed, and is the only
    one when the page does not `explore`.
    """
    spec = spec or incr.Spec()
    columns = dict.fromkeys(filter(None, [spec.by, *by])) if explore else {}
    plan = spec.replace(by=None, trend=None)
    # How segments are corrected says nothing of rows for all units, where it can be refused.
    by_day = plan.replace(segment_correction=None, segment_fdr=None)
    picked = [spec.trend] if spec.trend else [incr.Spec(trend=one).trend for one in trend or ()]
    named = bool(spec.trend) or trend is not None  # None: the default, every trend
    trends = (picked if named else list(TREND)) if explore else []
    source, summed = _read_once(data, by_day, list(columns), trends)
    views = Views(whole=incr.analyze(source, plan), saved=spec.saved)
    for column in columns:
        found = _most(views, f"{SEGMENTS} of {column}", source, plan, by=column)
        if found is not None:
            views.split(found)
    for column in (None, *columns):
        shown, view = views.days, DAYS
        if column:
            shown, view = views.split_days, f"{SEGMENTS} of {column} and by day"
        for one in trends:
            held = source if one == summed else data
            found = _most(views, f"{view}, {one}", held, by_day, by=column, trend=one)
            if found is not None:
                shown.append(found)
        # Without a window every unit is complete at once: no view of its own, unless it was named.
        if trends and not (named or column):
            if _counted(shown, "completed") in ([], _counted(shown, "cumulative")):
                trends.remove("completed")
                shown[:] = [one for one in shown if one.spec.trend != "completed"]
                views.forget(f"{view}, completed")
    views.checks = views.ask("Checks of the data", lambda: incr.health.check(source, plan))
    views.shares = views.ask(SHARES, lambda: incr.health.by_day(data, plan))
    if explore and not columns:
        views.missing.append(Missing((SEGMENTS,), "no column was named", "by='<column>'"))
    if explore and named and not picked:
        route = "trend='daily', or leave trend= out for the default trends"
        views.missing.append(Missing((DAYS, SPLIT_DAYS), "no trend was asked for", route))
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
    by, trend = ", by='<column>'", ", trend='cumulative'"
    calls = {
        WHOLE: (views.whole, ""),
        SEGMENTS: (views.splits, by),
        DAYS: (views.days, trend),
        SPLIT_DAYS: (views.split_days, by + trend),
    }
    for view, (held, options) in calls.items():
        if not held:
            route = f"incr.analyze(data, spec{options}) among the results"
            views.missing.append(Missing((view,), GIVEN, route))
    route = "incr.dashboard.html(data, spec) in place of the results"
    views.missing.append(Missing((SHARES,), GIVEN, route))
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


def _most(views: Views, view: str, data: object, plan: incr.Spec, **reading: str | None) -> Any:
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


def _counted(days: Sequence[incr.Result], trend: str) -> list[tuple]:
    """How many units each day of a trend counts."""
    rows = [row for one in days if one.spec.trend == trend for row in one.rows]
    return [(r.metric, r.arm, r.date, r.estimand, r.n_control, r.n_treatment) for r in rows]


def _logged(data: object) -> bool:
    """Whether the data is an `incr.Exposures`; asking its class would load the warehouse."""
    return getattr(data, "kind", None) == "exposures"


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
    lack = next(iter(views.missing), Missing((DAYS,), "nothing was asked for", "by='<column>'"))
    _refuse(f"the parts named have nothing to show: {lack.why}", lack.route, "parts")


def _refuse(reason: str, route: str, field: str = "data", **about: object) -> NoReturn:
    about = {"value": None} | about
    raise incr.InvalidArgument("invalid_option", field=field, route=route, reason=reason, **about)
