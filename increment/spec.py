"""The declared analysis as one value: its checks that need no data, saving and loading."""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import UTC, date, datetime
from difflib import get_close_matches
from os import PathLike
from pathlib import Path
from typing import Any, NoReturn, TypedDict, Unpack

from increment import __version__, _units
from increment.design import (
    Encouragement,
    Interleaved,
    Observational,
    Randomized,
    Sequential,
    label,
)
from increment.errors import (
    ALTERNATIVES,
    check_alpha,
    check_choice,
    check_fraction,
    check_text,
    hidden,
    keep,
    one_of,
    refuse,
)
from increment.metrics import (
    Kinded,
    Metric,
    as_call,
    conflict,
    from_call,
    has_kind,
    made_by,
    written,
)

# A row for every day: from that day's data alone; from all data up to it; or from the same, with a
# unit counted only once its metric's window is over.
TRENDS = ("daily", "cumulative", "completed")
CORRECTIONS = ("fdr", "bonferroni", "none")
GOOD = {"greater": "higher", "less": "lower"}  # the good side a one-sided `alternative` points to
COLUMNS = ("arm", "unit", "by", "exposed", "date")
FORMAT = 1  # of saved files; a file with another number is refused
UNIT_VALUES = ("prior", "index")  # the options of a metric whose values are a unit's
VALUES = {
    value.kind: value
    for value in (Randomized, Encouragement, Interleaved, Observational, Sequential)
}
_UNSET: Any = None


class Unsplit(TypedDict, total=False):
    """The keywords of a `Spec` but `by`, for the calls that take them in `**given`."""

    metrics: Iterable[Metric] | None
    arm: str | None
    control: str | float | None
    unit: str | None
    exposed: str | None
    date: str | None
    trend: str | None
    design: Kinded | None
    alpha: float | None
    alternative: str | None
    fdr: float | None
    segment_correction: str | None
    segment_fdr: float | None
    sequential: Sequential | None


class Given(Unsplit, total=False):
    """The keywords of a `Spec`."""

    by: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Spec:
    """The keywords of `analyze` as one value; whatever can be refused without data is.

    A keyword left out, or given as None, is unset: it can still be given beside the spec.
    """

    metrics: Sequence[Metric] | None = None
    arm: str | None = None  # the column of each unit's arm
    control: str | float | None = None  # the arm the others are compared with, kept as text
    unit: str | None = None  # the column of unit ids; None: every row is a unit
    by: str | None = None  # the column rows are split by, known before the experiment
    exposed: str | None = None  # the column of when a unit entered
    date: str | None = None  # the column of each row's day, when rows are per unit and day
    trend: str | None = None  # one of TRENDS: a row for every day
    design: Kinded = field(default=_UNSET)  # Randomized() when unset; else a design with a `kind`
    alpha: float = _UNSET  # 0.05 when unset
    alternative: str = _UNSET  # "two-sided" when unset
    fdr: float = _UNSET  # 0.10 when unset: the false discovery rate of secondaries
    segment_correction: str | None = None  # one of CORRECTIONS; None: `segment_rule` says which
    segment_fdr: float | None = None  # None: `segment_rule` says how much
    sequential: Sequential | None = None
    declared: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)
    # the keywords that were given, which no other place may then give again
    saved: str | None = field(default=None, init=False, repr=False, compare=False)
    # when the file it was loaded from was written, by that file; None once a keyword is added

    def __post_init__(self) -> None:
        given = tuple(name for name in KEYWORDS if getattr(self, name) is not None)
        unset = {name: one for name, one in DEFAULTS.items() if getattr(self, name) is None}
        keep(self, declared=given, **unset)
        _check_words(self)
        _check_design(self)
        _check_metrics(self)
        _check_plan(self)
        _check_combinations(self)
        for word in _units.words(self.design, self.metrics or (), self.sequential):
            check = _units.find(word, "check")
            if check is not None:
                check(self)

    def __repr__(self) -> str:
        """The call that makes it, with the keywords that were given."""
        held = {name: getattr(self, name) for name in self.declared}
        if self.metrics is not None:
            held["metrics"] = list(self.metrics)
        return f"incr.Spec({', '.join(f'{name}={value!r}' for name, value in held.items())})"

    @property
    def segment_rule(self) -> tuple[str, float]:
        """How segments are selected together: the correction, and the rate "fdr" is held at."""
        by_plan = 0.10 if self.sequential is None else self.fdr
        rate = by_plan if self.segment_fdr is None else self.segment_fdr
        if self.trend is not None:  # rows of days are for watching: none is selected
            return self.segment_correction or "none", rate
        by_design = "none" if self.design.kind == "encouragement" else "fdr"
        if self.sequential is not None and self.sequential.method == "asymptotic":
            by_design = "bonferroni"
        return self.segment_correction or by_design, rate

    def replace(self, **changes: Unpack[Given]) -> "Spec":
        """The spec with some keywords changed; None unsets one."""
        check_names(changes)
        return Spec(**{name: getattr(self, name) for name in self.declared} | changes)

    def adding(self, **given: Unpack[Given]) -> "Spec":
        """The spec with the keywords passed beside it; one it already sets is refused."""
        check_names(given)
        given = {name: value for name, value in given.items() if value is not None}
        for name in given:
            if name in self.declared:
                route = f"spec.replace({name}=...) or without {name}="
                conflict(name, given[name], route, "the spec already sets it")
        return self.replace(**given) if given else self

    def names(
        self, declares: Mapping[str, str] | None = None, *, control: bool = True
    ) -> dict[str, str | None]:
        """The arm, unit, by, exposed and date columns and the control, wherever each is declared.

        `declares` is what the data itself says, by the same words; data with its own days, such as
        an `Exposures`, must say `date` too. A name given twice is refused, and so is one missing
        that this analysis needs. Metrics the data declares are first put in with `adding`.
        """
        found = {name: getattr(self, name) for name in (*COLUMNS, "control")}
        sources = {"the data": declares or {}, "the design": _declares(self.design)}
        for source, said in sources.items():
            for name, value in said.items():
                if source == "the data" and found.get(name) == value:
                    continue  # one spec serves a warehouse and the table of units saved from it
                if found.get(name) is not None:
                    conflict(name, found[name], f"without {name}=", f"{source} says it")
                found[name] = value
        _check_columns(self, found)
        _check_clusters(self, found)
        routes = {"metrics": "[incr.mean('<column>')]", "control": "'<the control arm>'"}
        for name, why in _needed(self, control=control):
            if (self.metrics if name == "metrics" else found[name]) is None:
                route = f"{name}={routes.get(name, "'<column>'")}"
                refuse("missing_option", field=name, value=None, route=route, reason=why)
        if self.sequential is not None:
            _check_expected(self.sequential)
        return found

    def to_dict(self) -> dict[str, object]:
        """The keywords given, as plain data for `from_dict`."""
        found: dict[str, object] = {}
        for name in self.declared:
            value = getattr(self, name)
            if name == "metrics":
                found[name] = [_dump_metric(metric) for metric in value]
            else:
                found[name] = value if isinstance(value, str | float) else dump_value(value)
        return found

    @classmethod
    def from_dict(cls, saved: Mapping[str, object]) -> "Spec":
        """The spec `to_dict` described, checked again."""
        if not isinstance(saved, Mapping):
            unreadable(saved, "it does not hold the keywords of a spec", "saved")
        for name in saved:
            if name not in KEYWORDS:
                unreadable(name, "a spec has no such keyword", "saved")
        given = dict(saved)
        try:
            if "metrics" in given:
                given["metrics"] = tuple(map(_load_metric, given["metrics"]))
            for name in ("design", "sequential"):
                if name in given:
                    given[name] = load_value(given[name])
        except (TypeError, KeyError, AttributeError, ValueError) as broken:
            unreadable(type(broken).__name__, "a value in it has the wrong shape", "saved")
        return cls(**given)

    def save(self, path: str | PathLike) -> None:
        """Write the spec to a file that `incr.load` reads, with the moment it was saved.

        A result made with the loaded spec, and nothing beside it, says when that was.
        """
        write_file(path, "spec", self.to_dict(), saved=now())


KEYWORDS = tuple(one.name for one in fields(Spec) if one.init)
DEFAULTS = {"design": Randomized(), "alpha": 0.05, "alternative": "two-sided", "fdr": 0.10}


def unmeasured(spec: Spec) -> Spec:
    """The spec for a reader asked about the units alone, with no metric and not lacking one.

    It is for reading only: a file could not hold it.
    """
    found = spec.replace(metrics=None)
    keep(found, metrics=())
    return found


def spec_in(saved: Mapping[str, object], source: str) -> Spec:
    """The spec in the keys of a saved file, with when it was saved if the file says so."""
    spec = Spec.from_dict(saved["body"])
    try:
        keep(spec, saved=check_moment(saved.get("saved")))
    except ValueError as broken:
        unreadable(source, str(broken))
    return spec


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def check_moment(when: object) -> str | None:
    """A moment as `now` writes it, or None; ValueError for anything else."""
    if when is not None and (not isinstance(when, str) or not datetime.fromisoformat(when).tzinfo):
        raise ValueError(f"{when!r} is no moment with its time zone")
    return when


def write_file(
    path: str | PathLike, holds: str, body: Mapping[str, object], **beside: object
) -> None:
    """Write plain data to a file that `incr.load` reads."""
    Path(path).write_text(file_text(holds, body, **beside), encoding="utf-8")


def file_text(holds: str, body: Mapping[str, object], **beside: object) -> str:
    """Plain data as JSON, stamped with the format and the word for what it holds.

    `beside` are further keys for whoever keeps the file; of these `incr.load` reads only when a
    spec was `saved`.
    """
    stamped = beside | {"format": FORMAT, "release": __version__, "holds": holds, "body": body}
    return json.dumps(stamped, allow_nan=False, indent=1) + "\n"


def parse_file(written: str | bytes, source: str) -> dict[str, object]:
    """The keys of a saved file, `holds` and `body` among them; another format is refused."""
    try:
        saved = json.loads(written.decode() if isinstance(written, bytes) else written)
        stamp, _, _ = (saved[name] for name in ("format", "holds", "body"))
    except (ValueError, KeyError, TypeError):
        from increment._moved import STAY, is_old

        if is_old(written):
            reason = "increment 0.1 saved it, and this release does not read it"
            route = f"{STAY} in another environment, or the same analysis again and .save(path)"
            refuse("stale_artifact", field="path", value=source, route=route, reason=reason)
        unreadable(source, "it is not a file incr saved")
    if type(stamp) is not int or stamp != FORMAT:
        writer = f"incr {saved.get('release', 'of the release that wrote it')}"
        route = f"{writer}, or the same call again and .save(path)"
        refuse("stale_artifact", field="format", value=stamp, allowed=FORMAT, route=route)
    return saved


def dump_value(value: Any) -> dict[str, object]:
    """A design, a sequential plan or a unit's value as plain data under its kind."""
    if type(value) not in VALUES.values():
        return {**value.to_dict(), "kind": value.kind}
    held = {one.name: getattr(value, one.name) for one in fields(value)}
    given = {name: item for name, item in held.items() if item is not None}
    for name, item in given.items():
        if callable(item):
            route = f"design=incr.{type(value).__name__}(..., {name}=None)"
            reason = "a file cannot hold a function"
            refuse("unsupported", field=name, value=item, route=route, reason=reason)
    copied = {name: dict(item) for name, item in given.items() if isinstance(item, Mapping)}
    return {"kind": value.kind} | given | copied


def load_value(saved: Mapping[str, object]) -> object:
    """The value `dump_value` described; a unit's own is read by its unit."""
    kind = saved["kind"]
    if kind not in VALUES:
        return _units.require(kind, "load")(saved)
    return VALUES[kind](**{name: item for name, item in saved.items() if name != "kind"})


def _dump_metric(metric: Metric) -> dict[str, object]:
    if metric.fn is not None:
        route, reason = f"without {written(metric)}", "a file cannot hold a function"
        refuse("unsupported", field="fn", value=metric.fn, route=route, reason=reason)
    found = as_call(metric)
    for name in UNIT_VALUES:
        if (value := getattr(metric, name)) is not None:
            found[name] = dump_value(value)
    return found


def _load_metric(saved: Mapping[str, object]) -> Metric:
    values = {name: load_value(saved[name]) for name in UNIT_VALUES if name in saved}
    return from_call({**saved, **values})


# The checks, in the order a spec with several faults reports them


def check_names(given: Mapping[str, object]) -> None:
    """Refuse a keyword that no spec has, with the one that may have been meant."""
    for name in given:
        if name not in KEYWORDS:
            near = [f"{one}=" for one in get_close_matches(name, KEYWORDS, n=1)]
            near = ["alpha=<one minus the confidence>"] if name == "confidence" else near
            route, value = " or ".join([*near, f"without {name}="]), given[name]
            refuse("invalid_option", field=name, value=value, allowed=KEYWORDS, route=route)


def _check_words(spec: Spec) -> None:
    """Each keyword by itself."""
    keep(spec, alpha=check_alpha(spec.alpha))
    check_choice("alternative", spec.alternative, ALTERNATIVES)
    keep(spec, fdr=check_fraction("fdr", spec.fdr, 0.1))
    if spec.segment_correction is not None:
        check_choice("segment_correction", spec.segment_correction, CORRECTIONS)
    if spec.segment_fdr is not None:
        keep(spec, segment_fdr=check_fraction("segment_fdr", spec.segment_fdr, 0.1))
    if isinstance(spec.by, list | tuple):
        route = "by='<one column>' or by='<a column that joins them>'"
        reason = "a call splits by one column"
        refuse("invalid_option", field="by", value=spec.by, route=route, reason=reason)
    for name in COLUMNS:
        if getattr(spec, name) is not None:
            check_text(name, getattr(spec, name))
    if spec.trend is not None:
        check_choice("trend", spec.trend, TRENDS)
    if not has_kind(spec.design) or spec.design.kind == "sequential":
        route, reason = "design=incr.Randomized()", "a design is a value, with its parentheses"
        refuse("invalid_option", field="design", value=spec.design, route=route, reason=reason)
    if spec.sequential is not None and not isinstance(spec.sequential, Sequential):
        route = "sequential=incr.Sequential(method='exact')"
        refuse("invalid_option", field="sequential", value=spec.sequential, route=route)


def _check_design(spec: Spec) -> None:
    """The control, and what the design says of it."""
    if spec.control is not None:
        control = label(spec.control)
        if control is None or isinstance(spec.control, date):  # a day is taken as text only
            route = f"control={control or '<the control arm>'!r}"
            refuse("invalid_option", field="control", value=spec.control, route=route)
        keep(spec, control=control)
    for name in _declares(spec.design):
        if name in spec.declared:
            conflict(name, getattr(spec, name), f"without {name}=", "the design already says it")
    shares = getattr(spec.design, "allocation", None)
    if shares is not None and spec.control is not None and spec.control not in shares:
        reason = "the allocation needs a share for the control"
        value, allowed, route = spec.control, tuple(shares), one_of("control", shares)
        given = {"value": value, "allowed": allowed, "route": route, "reason": reason}
        refuse("unknown_control", field="control", **given)


def _check_metrics(spec: Spec) -> None:
    """One metric or several, with names of their own."""
    if spec.metrics is None:
        return
    given = spec.metrics
    several = isinstance(given, Iterable) and not isinstance(given, str)
    metrics = tuple(given) if several else (given,)
    wrong = [metric for metric in metrics if not isinstance(metric, Metric)]
    if wrong or not metrics:
        value = hidden(wrong[0]) if wrong else given
        column = "<column>"
        if len(metrics) == 1 and isinstance(wrong[0], str):  # several may be a column of the data
            value = column = wrong[0]
        route = f"metrics=[incr.mean({column!r})]"
        if wrong and has_kind(wrong[0]) and wrong[0].kind == "index":
            route = "metrics=[incr.long_term(<the index>)]"
        reason = "a metric is a call that says its kind"
        refuse("invalid_option", field="metrics", value=value, route=route, reason=reason)
    keep(spec, metrics=metrics)
    seen = set()
    for metric in metrics:
        if metric.name in seen:
            route = written(metric, "name='<another name>'")
            refuse("duplicate_metric_name", field="metrics", value=metric.name, route=route)
        seen.add(metric.name)


def _check_plan(spec: Spec) -> None:
    """The side and the level against the roles."""
    margins = [m for m in spec.metrics or () if (m.margin_lift or m.margin_diff) is not None]
    good = GOOD.get(spec.alternative)
    primaries = [m for m in spec.metrics or () if m.role == "primary"]
    for metric in primaries:  # one with a margin too, though its test has a side of its own
        if good and metric.better not in (None, good):
            route = "alternative='two-sided'"
            if not any(one.better == good for one in primaries):
                other = "less" if good == "higher" else "greater"
                route = f"alternative={other!r} or {route}"
            reason = f"{metric.name!r} is better when {metric.better}"
            conflict("alternative", spec.alternative, route, reason)
    if spec.alpha >= 0.5 and (good or margins):
        reason = "a one-sided test, which every margin asks for, needs a level below one half"
        route = "alpha=0.05"
        refuse("out_of_range", field="alpha", value=spec.alpha, route=route, reason=reason)


def _check_combinations(spec: Spec) -> None:
    """Options that cannot hold together, for reasons that belong to no unit."""
    _check_clusters(spec)
    _check_columns(spec, {name: getattr(spec, name) for name in COLUMNS})
    for metric in spec.metrics or ():
        if metric.missing == "skip" and spec.date is not None:
            route = " or ".join(written(metric, f"missing={word!r}") for word in ("refuse", "zero"))
            reason = "rows are per unit and day, and a unit is left out as a whole"
            refuse("unsupported", field="missing", value="skip", route=route, reason=reason)
        if spec.trend is not None:
            _check_days(spec, metric)
    if spec.trend is not None and spec.segment_correction == "fdr":
        route = "segment_correction='bonferroni' or without segment_correction="
        if spec.segment_fdr is not None:
            route = route.replace(" or", " without segment_fdr= or") + " and segment_fdr="
        reason = "rows of days are for watching, and none is selected"
        value = spec.segment_correction
        refuse("unsupported", field="segment_correction", value=value, route=route, reason=reason)
    correction = spec.segment_correction or spec.segment_rule[0]
    pooled = correction == "fdr" or (correction == "bonferroni" and spec.sequential is not None)
    if spec.segment_fdr is not None and not pooled:
        route, reason = "without segment_fdr=", f"the correction is {correction!r}"
        if spec.design.kind != "encouragement" and spec.trend is None:
            route = f"segment_correction='fdr' or {route}"
        conflict("segment_fdr", spec.segment_fdr, route, reason)
    if spec.sequential is not None:
        _check_sequential(spec)


def _check_days(spec: Spec, metric: Metric) -> None:
    """What a metric with rows by day cannot have, whatever the source."""
    limits = [name for name in ("cap", "floor") if getattr(metric, name) is not None]
    if limits:
        value, without = getattr(metric, limits[0]), " and ".join(f"{name}=" for name in limits)
        route = f"{written(metric)} without {without} or without trend="
        reason = "a limit is on a unit's whole total, not on its total up to a day"
        refuse("unsupported", field=limits[0], value=value, route=route, reason=reason)
    if metric.band is not None and metric.band[1] is None and spec.trend != "cumulative":
        first = metric.band[0]
        route = "trend='cumulative'"
        if spec.trend == "completed":  # a window with an end is only over under this trend
            route = written(metric, f"band=({first}, <the first day left out>)") + " or " + route
        reason = "a band without an end is never over"
        refuse("unsupported", field="band", value=first, route=route, reason=reason)


def _check_columns(spec: Spec, names: Mapping[str, str | None]) -> None:
    """One column in two roles: an outcome, a covariate or the segment that is also something else.

    `names` says which columns are which: the spec's own, or in `Spec.names` those of all sources.
    """
    metrics, by = spec.metrics or (), names["by"]
    uptake = getattr(spec.design, "uptake", None)
    roles = {name: names[name] for name in ("arm", "unit", "date", "exposed")}
    roles["cluster"] = getattr(spec.design, "cluster", None)
    taken = {column: role for role, column in roles.items() if column}
    for metric in metrics:
        for column in metric.measured:
            if column in taken:
                route = written(metric, other=column)
                conflict("metrics", column, route, f"it is the {taken[column]} column")
        reasons = {names["arm"]: "it is the arm column"}
        reasons |= {uptake: "it is the uptake column, which is known only after assignment"}
        for column in metric.covariates:
            if column in reasons:
                route = f"{written(metric)} without covariate="
                conflict("covariate", column, route, reasons[column])
    taken |= {column: "metric" for metric in metrics for column in metric.columns}
    taken |= {uptake: "uptake"}
    if by is not None and by in taken:
        route = "by='<another column>' or without by="
        conflict("by", by, route, f"it is the {taken[by]} column")


def _check_clusters(spec: Spec, names: Mapping[str, str | None] | None = None) -> None:
    """Whole clusters were assigned: what no estimate over clusters exists for.

    With the `names` of all sources, a band is refused too where no source has its own days:
    it would need `date=`, which is refused here.
    """
    if getattr(spec.design, "cluster", None) is None:
        return
    faults = []
    if spec.date or spec.trend:
        # A table of days has more rows than units: dropping date= alone does not mend it.
        windows = {
            name: any(getattr(metric, name) is not None for metric in spec.metrics or ())
            for name in ("days", "band")
        }
        windowed = any(windows.values())
        given = {"date": spec.date, "trend": spec.trend} | windows
        without = " and ".join(f"{name}=" for name, value in given.items() if value)
        route = f"without {without}, on a table with one row per unit"
        route += ", its days in the window added up" if windowed else ""
        name = "date" if spec.date else "trend"
        if any(metric.band and made_by(metric) == "retention" for metric in spec.metrics or ()):
            route += ", and incr.conversion in place of incr.retention"
        faults.append((name, given[name], route))
    for metric in spec.metrics or ():
        if metric.adjusted and spec.design.kind != "randomized":
            columns = ", ".join(metric.covariates)
            faults.append(("covariate", columns, f"{written(metric)} without covariate="))
        elif metric.covariate_missing == "indicator":  # a gap is a cluster's share, never a unit's
            filled = written(metric, "covariate_missing='mean'")
            route = f"{filled} or {written(metric)} without covariate= and covariate_missing="
            faults.append(("covariate_missing", "indicator", route))
        open_band = bool(metric.band and names and names["date"] is None)
        if metric.kind == "quantile" or (open_band and made_by(metric) == "retention"):
            faults.append(("metrics", metric.name, f"without {written(metric)}"))
        elif open_band:
            faults.append(("band", metric.band[0], f"{written(metric)} without band="))
        if metric.method == "exact":
            faults.append(("method", metric.method, f"{written(metric)} without method="))
        if metric.days is not None:
            faults.append(("days", metric.days, f"{written(metric)} without days="))
    if faults:
        name, value, route = faults[0]
        reason = "it has no estimate when whole clusters were assigned"
        refuse("unsupported", field=name, value=value, route=route, reason=reason)


def _check_sequential(spec: Spec) -> None:
    """What a plan of looks needs declared before the first one."""
    design, reason = spec.design, "looks need each unit drawn on its own, at planned shares"
    value = getattr(design, "scheme", design.kind)
    if value != "independent":
        # A switchback has no scheme to name: show the looks that were asked for.
        value = repr(spec.sequential) if design.kind == "switchback" else value
        route = "without sequential="
        refuse("unsupported", field="sequential", value=value, route=route, reason=reason)
    if design.allocation is None:
        shares = "{'<control>': <share>, '<a treatment arm>': <share>}"
        route = f"design=incr.{type(design).__name__}(..., allocation={shares})"
        refuse("missing_option", field="allocation", value=None, route=route, reason=reason)
    if spec.by is not None and spec.by not in (spec.sequential.segments or {}):
        route = f"sequential=incr.Sequential(..., segments={{{spec.by!r}: ['<value>']}})"
        reason = "segments are fixed before any outcome is read"
        refuse("missing_option", field="segments", value=None, route=route, reason=reason)


def _needed(spec: Spec, *, control: bool) -> list[tuple[str, str]]:
    """The names this analysis cannot do without, and why; a control only where arms are compared."""
    windowed = [m for m in spec.metrics or () if m.days is not None or m.band is not None]
    needed = [("metrics", "there is nothing to compare without one")]
    needed += [("arm", "it is the column of each unit's arm")]
    if control:
        needed += [("control", "it is the arm the others are compared with")]
    if spec.sequential is not None:
        needed += [("unit", "a look checks earlier units"), ("exposed", "a look orders units")]
    if spec.trend is not None or windowed:
        why = "days are counted from exposure"
        needed += [("date", "it is the day of each row"), ("exposed", why)]
    if spec.date is not None:
        needed += [("unit", "rows are per unit and day")]
    return needed


def _check_expected(looks: Sequential) -> None:
    """A plan of asymptotic looks says how many units it expects, unless it is only being sized."""
    if looks.method == "asymptotic" and looks.expected_units is None:
        route = (
            "sequential=incr.Sequential(..., expected_units=<about how many users you expect in "
            "control and one treatment arm together>) or sequential=incr.sample_size(<a baseline>, "
            "<this spec>, lift=<the lift to find>).sequential"
        )
        reason = "the interval of each comparison is narrowest at that number of users"
        refuse("missing_option", field="expected_units", value=None, route=route, reason=reason)


def _declares(design: object) -> Mapping[str, str]:
    return getattr(design, "declares", {})


def unreadable(source: object, reason: str, field: str = "path") -> NoReturn:
    """Refuse a file, or data once saved, that does not hold what it should."""
    route = "a file or data that incr saved, or the same call again and .save(path)"
    refuse("unreadable", field=field, value=source, route=route, reason=reason)
